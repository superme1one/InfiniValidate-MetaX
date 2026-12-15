#include "launch_policy.hpp"
#include <cassert>
int main(){
    assert(iv_rope_prefill64(true,true,true,true,16,28,2048,64,1024));
    assert(iv_rope_prefill64(true,true,true,true,16,28,2,64,64));
    assert(!iv_rope_prefill64(false,true,true,true,16,28,2048,64,1024));
    assert(!iv_rope_prefill64(true,false,true,true,16,28,2048,64,1024));
    assert(!iv_rope_prefill64(true,true,false,true,16,28,2048,64,1024));
    assert(!iv_rope_prefill64(true,true,true,false,16,28,2048,64,1024));
    assert(!iv_rope_prefill64(true,true,true,true,4,28,2048,64,1024));
    assert(!iv_rope_prefill64(true,true,true,true,16,32,2048,64,1024));
    assert(!iv_rope_prefill64(true,true,true,true,16,28,1,64,1024));
    assert(!iv_rope_prefill64(true,true,true,true,16,28,0,64,1024));
    assert(!iv_rope_prefill64(true,true,true,true,16,28,2048,32,1024));
    assert(!iv_rope_prefill64(true,true,true,true,16,28,2048,64,32));
}
