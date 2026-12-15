"""Independent CPU numerical oracles for native MetaX gradients and optimizers."""

if __name__ == "__main__":
    import ctypes
    import json
    import pathlib
    import sys
    import time
    import traceback

    import numpy as np
    import infinicore as ic
    from infinicore.autograd import Parameter, Value
    from infinicore.optim import SGD, AdamW

    ROOT = pathlib.Path(__file__).resolve().parent
    OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "native_results.json"
    dev = ic.device("cuda", 0)
    ic.set_device(dev)
    assert str(dev._underlying.type) == "Type.METAX"
    rows = []
    start = time.time()

    def native(a):
        ic.set_device(dev)
        return ic.from_numpy(np.asarray(a, dtype=np.float32).copy()).to(dev)

    def host(t):
        assert str(t.device) == str(dev) and t.dtype == ic.float32
        ic.set_device(dev)
        ic.sync_device()
        cpu = t.contiguous().to(ic.device("cpu", 0))
        ic.sync_device()
        a = (
            np.ctypeslib.as_array((ctypes.c_float * cpu.numel()).from_address(cpu.data_ptr()))
            .copy()
            .reshape(cpu.shape)
        )
        ic.set_device(dev)
        return a

    def compare(a, b, atol=2e-5, rtol=2e-4):
        a = np.asarray(a)
        b = np.asarray(b)
        assert a.shape == b.shape and np.isfinite(a).all()
        error = float(np.max(np.abs(a - b)))
        assert np.allclose(a, b, atol=atol, rtol=rtol), (error, a, b)
        return error

    def run(name, fn):
        try:
            details = fn()
            row = dict(name=name, passed=True, details=details)
        except Exception as exc:
            row = dict(
                name=name, passed=False, error=repr(exc), traceback=traceback.format_exc()
            )
        rows.append(row)
        print(json.dumps(row), flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(
            json.dumps(
                dict(
                    status="passed" if all(r["passed"] for r in rows) else "failed",
                    backend="MetaX",
                    dtype="float32",
                    cases=rows,
                    seconds=time.time() - start,
                ),
                indent=2,
            )
        )

    rng = np.random.default_rng(20261105)
    xs = rng.normal(size=(6, 3)).astype(np.float32)
    ys = rng.normal(size=(6, 2)).astype(np.float32) * 0.3
    weights = [
        rng.normal(size=s).astype(np.float32) * 0.25 for s in [(3, 4), (1, 4), (4, 2), (1, 2)]
    ]

    def forward(ps, x, y):
        z = (x @ ps[0] + ps[1]).sigmoid() @ ps[2] + ps[3]
        d = z - y
        return (d * d).mean()

    def oracle(arrays):
        w, b, v, c = [p.astype(np.float64) for p in arrays]
        z = 1 / (1 + np.exp(-(xs.astype(np.float64) @ w + b)))
        return float(np.mean((z @ v + c - ys) ** 2))

    def gradients():
        ps = [Parameter(native(w)) for w in weights]
        loss = forward(ps, Value(native(xs)), Value(native(ys)))
        loss.backward()
        loss_error = compare(host(loss.data), np.array([[oracle(weights)]]))
        errors = []
        for i, p in enumerate(ps):
            expected = np.zeros_like(weights[i], dtype=np.float64)
            for index in np.ndindex(expected.shape):
                plus = [a.astype(np.float64) for a in weights]
                minus = [a.astype(np.float64) for a in weights]
                plus[i][index] += 1e-5
                minus[i][index] -= 1e-5
                expected[index] = (oracle(plus) - oracle(minus)) / 2e-5
            errors.append(compare(host(p.grad), expected))
        before = [host(p.grad) for p in ps]
        forward(ps, Value(native(xs)), Value(native(ys))).backward()
        for p, a in zip(ps, before):
            compare(host(p.grad), 2 * a)
        return dict(
            loss_error=loss_error,
            max_gradient_errors=errors,
            finite_difference_step=1e-5,
            gradient_accumulation=True,
        )

    run("mlp_gradients_finite_difference_and_accumulation", gradients)

    def updates(kind):
        initial = rng.normal(size=(3, 7)).astype(np.float32) * 0.2
        p = Parameter(native(initial))
        lr = 0.03
        wd = 0.02
        opt = (
            SGD([p], lr=lr, momentum=0.8, weight_decay=wd)
            if kind == "SGD"
            else AdamW([p], lr=lr, betas=(0.8, 0.95), weight_decay=wd)
        )
        expected = initial.astype(np.float64)
        m = np.zeros_like(expected)
        v = np.zeros_like(expected)
        maxerr = 0.0
        for step in range(1, 21):
            g = rng.normal(size=initial.shape).astype(np.float32) * 0.2
            if step == 7:
                g.fill(0)
            p.grad = native(g)
            opt.step()
            if kind == "SGD":
                m = 0.8 * m + g + wd * expected
                expected -= lr * m
            else:
                m = 0.8 * m + 0.2 * g
                v = 0.95 * v + 0.05 * g.astype(np.float64) ** 2
                expected = expected * (1 - lr * wd) - lr * (m / (1 - 0.8**step)) / (
                    np.sqrt(v / (1 - 0.95**step)) + 1e-8
                )
            maxerr = max(maxerr, compare(host(p.data), expected, atol=3e-6, rtol=2e-5))
        opt.zero_grad()
        assert p.grad is None
        snapshot = host(p.data)
        opt.step()
        compare(host(p.data), snapshot, 0, 0)
        return dict(
            steps=20,
            max_parameter_error=maxerr,
            zero_gradient_step=True,
            none_gradient_skipped=True,
        )

    run("sgd_momentum_weight_decay_against_numpy", lambda: updates("SGD"))
    run("adamw_bias_correction_against_numpy", lambda: updates("AdamW"))

    def training(kind):
        ps = [Parameter(native(w)) for w in weights]
        x = Value(native(xs))
        y = Value(native(ys))
        opt = SGD(ps, lr=0.2, momentum=0.8) if kind == "SGD" else AdamW(ps, lr=0.03)
        losses = []
        for step in range(100):
            opt.zero_grad()
            loss = forward(ps, x, y)
            loss.backward()
            opt.step()
            losses.append(float(host(loss.data).item()))
        assert np.isfinite(losses).all() and losses[-1] < losses[0] * 0.8
        return dict(
            steps=100,
            first_loss=losses[0],
            last_loss=losses[-1],
            loss_ratio=losses[-1] / losses[0],
            parameters_device=[str(p.data.device) for p in ps],
            gradients_device=[str(p.grad.device) for p in ps],
        )

    run("sgd_native_nonlinear_training", lambda: training("SGD"))
    run("adamw_native_nonlinear_training", lambda: training("AdamW"))

    def guards():
        rejected = []

        def reject(name, fn):
            try:
                fn()
            except (ValueError, TypeError, RuntimeError):
                rejected.append(name)
            else:
                raise AssertionError("accepted invalid input: " + name)

        p = Parameter(native([[1.0, 2.0]]))
        reject("non_scalar_backward", lambda: (p * p).backward())
        reject("gradient_shape", lambda: p.backward(native([[1.0]])))
        reject("duplicate_parameter", lambda: SGD([p, p]))
        reject("invalid_lr", lambda: AdamW([p], lr=-1))
        reject("invalid_reduction", lambda: p.sum(dim=2))
        loss = (p * p).sum()
        loss.backward()
        reject("reused_graph", loss.backward)
        stale = (p * p).sum()
        SGD([p], lr=0.01).step()
        reject("stale_parameter_graph", stale.backward)
        q = Parameter(native([[2.0, 3.0]]))
        r = (q * q).sum(dim=1, keepdim=False)
        r.backward()
        compare(host(q.grad), [[4.0, 6.0]])
        return dict(rejected=rejected, non_keepdim_reduction_passed=True)

    run("autograd_optimizer_contract_guards", guards)
    assert len(rows) == 6
    raise SystemExit(0 if all(r["passed"] for r in rows) else 1)
