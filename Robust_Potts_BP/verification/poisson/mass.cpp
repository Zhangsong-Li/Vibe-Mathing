// Upper bound on 1-v for one field of independent Poisson counts.
// x and S are integers in units of 1e-9. Mesh spacing 1/4.
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
using namespace std;
void check(bool x){if(!x){fprintf(stderr,"reference mass verification failed\n");exit(2);}}
inline double up(double x){return nextafter(x,INFINITY);}
inline double down(double x){return nextafter(x,-INFINITY);}
struct I{
    double a,b;
    I(double v=0.):a(v),b(v){}
    I(double l,double u):a(l),b(u){check(l<=u&&l>=-1.e90&&u<=1.e90);}
};
I operator+(I x,I y){return {down(x.a+y.a),up(x.b+y.b)};}
I operator-(I x,I y){return {down(x.a-y.b),up(x.b-y.a)};}
I operator*(I x,I y){
    if(x.a>=0.&&y.a>=0.)return {down(x.a*y.a),up(x.b*y.b)};
    return {down(min({x.a*y.a,x.a*y.b,x.b*y.a,x.b*y.b})),up(max({x.a*y.a,x.a*y.b,x.b*y.a,x.b*y.b}))};
}
I operator/(I x,I y){
    check(y.a>0.);
    return x*I(down(1./y.b),up(1./y.a));
}
I exponential(I x){
    check(-83<=x.a&&x.b<=83);
    x=x/1024.;
    I y=1.;
    for(int i=16;i>=1;--i)y=1.+(x*y)/i;
    y=y+I(-1.e-29,1.e-29);
    for(int i=0;i<10;++i)y=y*y;
    return y;
}
double negative_exp(double x){
    check(x>=0.&&x<=150.);
    // Lower bound exp(x) by a polynomial with nonnegative terms.
    double r=x*0x1p-8;
    double y=1.;
    for(int k=12;k>=1;k--)y=down(1.+down(down(y*r)/k));
    for(int k=0;k<8;k++)y=down(y*y);
    return up(1./y);
}
int run(int q,int X,int S){
    constexpr double den=1.e9;
    check(4<=q&&q<=10&&X>=20000000&&X<=995000000&&S>=100000000&&S<=1600000000);
    I x=I(X)/den,s=I(S)/den;
    I mu=s*(q-x)/x/x;
    I t=1.-x;
    check(mu.a>0.&&mu.b<=40000.);
    int mode=int(mu.a);
    check(mu.b<mode+2.);
    int w=int(14.*sqrt(mu.b)+110.);
    check((w-2.)*(w-2.)>=up(196.*up(mu.b+(w-2.)/3.))+1.);
    int L=max(0,mode-w),H=mode+w;
    vector<I> p(H-L+1);
    p[mode-L]=1.;
    for(int j=mode-1;j>=L;j--)p[j-L]=(p[j+1-L]*(j+1))/mu;
    for(int j=mode+1;j<=H;j++)p[j-L]=(p[j-1-L]*mu)/j;
    I total=0.;
    for(I a:p)total=total+a;
    for(I &v:p)v=v/total;
    // u for y=0, at the mode.
    check((mu*x).b<=82.);
    I seed=exponential(mu*x);
    for(int k=0;k<mode;k++)seed=seed*t;
    vector<I> u(H-L+1);u[mode-L]=seed;
    for(int j=mode-1;j>=L;j--){
        I z=u[j+1-L];
        u[j-L]=z.a>=1.e19?I(1.e19):z/t;
    }
    for(int j=mode+1;j<=H;j++){
        I z=u[j-1-L];
        u[j-L]=z.b<1.e-45?I(0.,1.e-45):z*t;
    }
    double result=0.;
    for(int i=-116;i<=116;i++){
        I y=.25*i;
        I r=exponential(y);
        double A=0.,B=0.;
        for(int j=L;j<=H;j++){
            I z=u[j-L]*r;
            if(z.a>=120.)continue;
            double t=p[j-L].b*negative_exp(max(0.,z.a));
            A+=t;
            B+=t*z.b;
        }
        A=A*(1.+1.e-10)+1.e-37;
        B=B*(1.+1.e-10)+1.e-37;
        check(A>0.&&A<=1.001&&B>0.&&B<.4);
        double v=B*B;
        for(int k=0;k<q-2;k++)v*=A;
        result+=v/r.a;
    }
    result=result*q*.25*(1.+1.e-8)+1.e-10;
    check(result>0.&&result<1.1);
    return int(result*den)+2;
}
int main(){
    check(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53);
    int q,x,s;
    while(scanf("%d%d%d",&q,&x,&s)==3){
        printf("%d\n",run(q,x,s));fflush(stdout);
    }
}
