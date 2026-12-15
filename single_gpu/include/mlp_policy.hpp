#pragma once
#include <cstddef>
#ifndef IV_MLP_PROFILE
#error exact profile required
#endif
static_assert(IV_MLP_PROFILE==1 || IV_MLP_PROFILE==2,"bounded profiles only");
namespace iv_mlp {
inline bool pack(size_t in,size_t out) {
 return IV_MLP_PROFILE==1 ? in==3584 && out==37888 : in==18944 && out==3584;
}
inline int select(size_t rows,size_t in,size_t out) {
 if(IV_MLP_PROFILE==1 && rows==32768 && in==3584 && out==37888)return 1;
 if(IV_MLP_PROFILE==2 && rows==2048 && in==18944 && out==3584)return 2;
 return 0;
}
}
