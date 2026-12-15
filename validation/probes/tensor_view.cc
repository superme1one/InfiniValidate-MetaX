#include "infinicore/context/context.hpp"
#include "infinicore/tensor.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

infinicore::Device parseDevice(int argc, char **argv) {
    using Type = infinicore::Device::Type;
    Type type = Type::CPU;

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--cpu") {
            type = Type::CPU;
        } else if (arg == "--nvidia") {
            type = Type::NVIDIA;
        } else if (arg == "--cambricon") {
            type = Type::CAMBRICON;
        } else if (arg == "--ascend") {
            type = Type::ASCEND;
        } else if (arg == "--metax") {
            type = Type::METAX;
        } else if (arg == "--moore") {
            type = Type::MOORE;
        } else if (arg == "--iluvatar") {
            type = Type::ILUVATAR;
        } else if (arg == "--qy") {
            type = Type::QY;
        } else if (arg == "--kunlun") {
            type = Type::KUNLUN;
        } else if (arg == "--hygon") {
            type = Type::HYGON;
        } else {
            throw std::runtime_error("unknown device flag: " + arg);
        }
    }

    return infinicore::Device(type, 0);
}

void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::string valuesString(const infinicore::Tensor &tensor) {
    auto result = tensor->to(infinicore::Device::cpu())->contiguous();
    const float *values = reinterpret_cast<const float *>(result->data());
    std::ostringstream stream;
    stream << "[";
    for (size_t i = 0; i < result->numel(); ++i) {
        if (i != 0) {
            stream << ", ";
        }
        stream << values[i];
    }
    stream << "]";
    return stream.str();
}

void runTensorNarrowTest(const infinicore::Device &selected_device) {
    using namespace infinicore;

    std::vector<float> input(3 * 4 * 5);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i);
    }

    auto host = Tensor::from_blob(
        input.data(), {3, 4, 5}, DataType::F32, Device::cpu());
    const std::vector<TensorSliceParams> slices = {
        {0, 1, 2},
        {1, 1, 2},
        {2, 2, 2},
    };

    const std::array<float, 8> expected = {
        27.0f, 28.0f, 32.0f, 33.0f,
        47.0f, 48.0f, 52.0f, 53.0f,
    };

    auto host_view = host->narrow(slices);
    auto host_result = host_view->contiguous();
    std::cout << "NATIVE_TENSOR_VIEW_HOST_VALUES="
              << valuesString(host_result) << std::endl;
    const float *host_actual =
        reinterpret_cast<const float *>(host_result->data());
    for (size_t i = 0; i < expected.size(); ++i) {
        require(host_actual[i] == expected[i],
                "host narrow materialization produced an incorrect value");
    }

    auto device_tensor = host->to(selected_device);
    auto view = device_tensor->narrow(slices);
    require(view->shape() == Shape({2, 2, 2}),
            "narrow returned an unexpected shape");
    require(view->strides() == Strides({20, 5, 1}),
            "narrow did not preserve source strides");
    require(view->device() == selected_device,
            "narrow view moved away from the selected device");

    auto result = view->contiguous()->to(Device::cpu())->contiguous();
    std::cout << "NATIVE_TENSOR_VIEW_DEVICE_VALUES="
              << valuesString(result) << std::endl;
    const float *actual = reinterpret_cast<const float *>(result->data());
    for (size_t i = 0; i < expected.size(); ++i) {
        require(actual[i] == expected[i],
                "narrow materialization produced an incorrect value");
    }

    // Regression: the view starts at an 8-byte-aligned address, but its
    // 5-element middle stride is only 4-byte aligned on alternating rows.
    // Rearrange must not select an unsafe 8-byte vector load merely from the
    // base pointer alignment.
    const std::vector<TensorSliceParams> multi_axis_slices = {
        {0, 1, 2},
        {1, 0, 4},
        {2, 2, 2},
    };
    const std::array<float, 16> multi_axis_expected = {
        22.0f, 23.0f, 27.0f, 28.0f,
        32.0f, 33.0f, 37.0f, 38.0f,
        42.0f, 43.0f, 47.0f, 48.0f,
        52.0f, 53.0f, 57.0f, 58.0f,
    };

    auto multi_axis_view = device_tensor->narrow(multi_axis_slices);
    require(multi_axis_view->shape() == Shape({2, 4, 2}),
            "multi-axis narrow returned an unexpected shape");
    require(multi_axis_view->strides() == Strides({20, 5, 1}),
            "multi-axis narrow did not preserve source strides");
    const auto source_address =
        reinterpret_cast<uintptr_t>(device_tensor->data());
    const auto view_address =
        reinterpret_cast<uintptr_t>(multi_axis_view->data());
    require(view_address - source_address == 22 * sizeof(float),
            "multi-axis narrow returned an unexpected byte offset");

    auto multi_axis_result =
        multi_axis_view->contiguous()->to(Device::cpu())->contiguous();
    std::cout << "NATIVE_TENSOR_MULTI_AXIS_VIEW_DEVICE_VALUES="
              << valuesString(multi_axis_result) << std::endl;
    const float *multi_axis_actual =
        reinterpret_cast<const float *>(multi_axis_result->data());
    for (size_t i = 0; i < multi_axis_expected.size(); ++i) {
        require(multi_axis_actual[i] == multi_axis_expected[i],
                "multi-axis narrow materialization produced an incorrect value");
    }

    bool rejected = false;
    try {
        (void)device_tensor->narrow({{1, 3, 2}});
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "out-of-range narrow was not rejected");
}

} // namespace

int main(int argc, char **argv) {
    try {
        const auto device = parseDevice(argc, argv);
        infinicore::context::setDevice(device);
        runTensorNarrowTest(device);
        std::cout << "NATIVE_TENSOR_VIEW_TEST_PASSED"
                  << " device=" << device.toString() << std::endl;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "NATIVE_TENSOR_VIEW_TEST_FAILED: "
                  << error.what() << std::endl;
        return 1;
    }
}
