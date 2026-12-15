#include "host_lengths.hpp"
#include <cassert>
#include <climits>
#include <iostream>
int main() {
    int32_t p[]={0,0},t[]={512,512};
    assert(iv_maca::uniform_lengths(p,t,2,512));
    p[0]=p[1]=512;t[0]=t[1]=513;
    assert(iv_maca::uniform_lengths(p,t,2,1));
    p[1]=511;assert(!iv_maca::uniform_lengths(p,t,2,1));p[1]=512;
    t[1]=514;assert(!iv_maca::uniform_lengths(p,t,2,1));t[1]=513;
    assert(!iv_maca::uniform_lengths(p,t,2,2));
    assert(!iv_maca::uniform_lengths(p,t,0,1));
    assert(!iv_maca::uniform_lengths(nullptr,t,2,1));
    assert(!iv_maca::uniform_lengths(p,nullptr,2,1));
    assert(!iv_maca::uniform_lengths(p,t,2,0));
    p[0]=p[1]=-1;assert(!iv_maca::uniform_lengths(p,t,2,514));
    p[0]=p[1]=INT_MAX-1;t[0]=t[1]=INT_MAX;
    assert(iv_maca::uniform_lengths(p,t,2,1));
    assert(!iv_maca::uniform_lengths(p,t,2,size_t(INT_MAX)+1));
    t[0]=t[1]=INT_MIN;assert(!iv_maca::uniform_lengths(p,t,2,1));
    std::cout << "13 host-only boundary cases passed\n";
}
