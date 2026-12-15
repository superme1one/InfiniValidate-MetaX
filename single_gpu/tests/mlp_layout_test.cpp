#include "mlp_policy.hpp"
#include <cassert>
#include <iostream>
int main(){
assert(iv_mlp::pack(3584,37888)==(IV_MLP_PROFILE==1));
assert(iv_mlp::pack(18944,3584)==(IV_MLP_PROFILE==2));
assert(!iv_mlp::pack(3584,73448));assert(!iv_mlp::pack(4096,37888));
assert(iv_mlp::select(32768,3584,37888)==(IV_MLP_PROFILE==1?1:0));
assert(iv_mlp::select(2048,18944,3584)==(IV_MLP_PROFILE==2?2:0));
for(auto n:{size_t(0),size_t(1),size_t(4),size_t(16),size_t(2047),size_t(2049),size_t(32767),size_t(32769)}){assert(!iv_mlp::select(n,3584,37888));assert(!iv_mlp::select(n,18944,3584));}
std::cout<<"22 profile-specific ownership/dispatch assertions passed; CPU only\n";
}
