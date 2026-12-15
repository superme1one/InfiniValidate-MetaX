#pragma once
#include <cstddef>
#include <cstdint>
#include <atomic>
namespace iv_last {
inline std::atomic<uint64_t> calls{0},rows{0},fallback{0};
inline bool eligible(bool enabled,bool all,bool graph,bool metax,bool bf16,bool is_static,size_t tp,size_t pp,size_t b,size_t s,size_t h,const int32_t* offsets,size_t count){
 if(!enabled||all||graph||!metax||!bf16||!is_static||tp!=1||pp!=1||h!=3584||!offsets||count!=b+1)return false;
 if(!((b==4&&s==512)||(b==16&&s==2048)))return false;
 for(size_t i=0;i<=b;++i)if(offsets[i]!=static_cast<int32_t>(i*s))return false;
 return true;
}
}
