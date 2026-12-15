#include "zero_policy.hpp"
#include <cassert>
#include <iostream>
int main(){size_t count=0;for(int m=0;m<2;++m)for(int c=0;c<2;++c)for(int g=0;g<2;++g)for(size_t n:{size_t(0),size_t(1),size_t(477102080)}){assert(iv_zero::eligible(m,c,g,n)==(m==1&&c==1&&g==0&&n!=0));++count;}std::cout<<"{\"cpu_cases\":"<<count<<"}\n";}
