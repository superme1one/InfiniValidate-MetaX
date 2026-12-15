#pragma once
#include <cstddef>
namespace iv_zero { inline bool eligible(bool metax,bool contiguous,bool graph,size_t bytes){return metax&&contiguous&&!graph&&bytes>0;} }
