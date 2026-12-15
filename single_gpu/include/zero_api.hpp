#pragma once
#include <infinicore/context/context.hpp>
namespace iv_zero { inline void launch(void* p,size_t bytes){infinicore::context::setDeviceMemoryAsync(p,0,bytes,infinicore::context::getStream());} }
