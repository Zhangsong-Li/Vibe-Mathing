#pragma once
// Uniform-prior second and third moments for a reference of independent counts.
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
using namespace std;
void check(bool x,int j=0){if(!x){fprintf(stderr,"reference moments failed at %d\n",j);exit(2);}}
inline double up(double x){return nextafter(x,INFINITY);}
inline double down(double x){return nextafter(x,-INFINITY);}
struct I{
    double a,b;
    I(double v=0.):a(v),b(v){}
    I(double l,double u):a(l),b(u){check(l<=u&&l>=-1.e200&&u<=1.e200);}};
I operator+(I x,I y){return {down(x.a+y.a),up(x.b+y.b)};}
I operator-(I x,I y){return {down(x.a-y.b),up(x.b-y.a)};}
I operator*(I x,I y){
    if(x.a>=0.&&y.a>=0.)return {down(x.a*y.a),up(x.b*y.b)};
    return {down(min({x.a*y.a,x.a*y.b,x.b*y.a,x.b*y.b})),up(max({x.a*y.a,x.a*y.b,x.b*y.a,x.b*y.b}))};
}
I operator/(I x,I y){check(y.a>0.,10);return x*I(down(1./y.b),up(1./y.a));}
I exponential(I x){
    check(-780.<=x.a&&x.b<=46.,20);
    x=x/4096.;
    I y=1.;
    for(int i=18;i>=1;--i)y=1.+(x*y)/i;
    y=y+I(-1.e-29,1.e-29);
    for(int i=0;i<12;++i)y=y*y;
    return y;
}
double mid(I x){
    check(x.a>=-1.e-100&&x.b<=up((1.+2.e-9)*x.a+1.e-52),23);
    return max(0.,(x.a+x.b)*.5);
}
constexpr double den=1.e8;
I nlog(I a){
    int n=0;
    while(a.a<.5){n++;a=2.*a;}
    check(n<=22&&a.b<1.01,24);
    auto series=[](I t){
        I y=(1.-t)/(1.+t),z=y*y;
        I f=0.;
        for(int j=26;j>=0;j--)f=1./I(2*j+1)+z*f;
        return 2.*y*f+I(-1.e-24,1.e-24);
    };
    return series(a)+n*series(.5);
}
