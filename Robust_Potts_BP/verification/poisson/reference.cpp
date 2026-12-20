// Quadrature for the independent Poisson reference experiment.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <vector>
#include <map>
using namespace std;
void ensure(bool b,const char*s){if(!b){fprintf(stderr,"Poisson test failed: %s\n",s);exit(2);}}
using Real=double;
inline double hi(double x){return nextafter(x,INFINITY);}
inline double lo(double x){return nextafter(x,-INFINITY);}
struct I{
    double a,b;
    I(double x=0.):a(x),b(x){}
    I(double l,double r):a(l),b(r){ensure(l<=r&&l>-1.e90&&r<1.e90,"interval");}
};
I operator+(I x,I y){return I(lo(x.a+y.a),hi(x.b+y.b));}
I operator-(I x,I y){return I(lo(x.a-y.b),hi(x.b-y.a));}
I operator*(I x,I y){
    if(x.a>=0.&&y.a>=0.)return I(lo(x.a*y.a),hi(x.b*y.b));
    return {lo(min({x.a*y.a,x.a*y.b,x.b*y.a,x.b*y.b})),hi(max({x.a*y.a,x.a*y.b,x.b*y.a,x.b*y.b}))};
}
I operator/(I x,I y){
    ensure(y.a>0.,"divisor");
    if(x.a>=0.)return {lo(x.a/y.b),hi(x.b/y.a)};
    return x*I(lo(1./y.b),hi(1./y.a));
}
double eupper(double x){
    // exp(-x) <= (1+x/2^27)^(-2^27)
    ensure(-32.<=x&&x<400.,"exp argument");
    double y=hi(1./lo(1.+x*0x1p-27));
    for(int i=0;i<27;++i)y=hi(y*y);
    ensure(y>0.&&y<1.e16,"exp bound");return y;
}
constexpr double den=100000000.;
struct Kernel{
    int q,r;
    I x,h,m,n;
    int stride;
    // weights t^j e^{-a t}, j=0,1,2 at t=(1-x)^i
    using Col=array<double,6>;
    vector<Col> pos,neg;
    I gp=1.,gn=1.;
    Col values(I v)const{
        Col t;
        for(int i=0;i<2;i++){
            I a=i?m:n;
            if(v.a>=240.){
                for(int j=0;j<3;j++)t[i*3+j]=1.e-40;
            }else{
                ensure(v.b<=241.,"large weight");
                double w=eupper(max(0.,(v*a).a));
                t[i*3]=w;
                t[i*3+1]=hi(w*v.b);
                t[i*3+2]=hi(t[i*3+1]*v.b);
            }
        }
        return t;
    }
    Kernel(int Q,int X,int B):q(Q),r(q-1),x(I(X)/den),m(1.-I(B)/den),n(1.+I(B)/den/r){
        ensure(5<=q&&q<=11&&B>=0&&B<=42000000&&X>=200000&&X<=39200000,"parameters");
        for(int j=64;j>=1;j--)h=x*(h+1./I(j));
        h=h+I(0.,1.e-25);
        stride=max(1,int(.45/h.b));ensure((h*stride).b<=.5&&stride*h.a>=.2,"mesh size");
        pos.push_back(values(gp));neg.push_back(values(gn));
    }
    void prepare(int small,int big){
        while((int)pos.size()<=big){
            if(gp.b>=1.e-45)gp=gp*(1.-x);
            else gp=I(0.,1.e-45);
            pos.push_back(values(gp));
        }
        while((int)neg.size()<=-small){
            if(gn.a<240.)gn=gn/(1.-x);
            if(gn.a>=240.)gn=240.;
            neg.push_back(values(gn));
        }
    }
    int evaluate(int S){
        ensure(10000000<=S&&S<=151000000,"signal");
        I mu=I(S)/den*(q-x)/x/x;
        double md=(mu.a+mu.b)*.5;
        int mode=int(md);
        ensure(mu.a>1.&&mu.b<=5.e6&&mode-1.<=mu.a&&mu.b<=mode+2.,"Poisson mode");
        int w=int(16.*sqrt(md)+134.);
        ensure((w-2.)*(w-2.)>=hi(256.*hi(mu.b+(w-2.)/3.))+1.,"Poisson tail");
        int L=max(0,mode-w),H=mode+w;
        ensure(H-L<100000,"summation length");
        vector<double> p(H-L+1);
        p[mode-L]=1.;
        for(int j=mode-1;j>=L;j--)p[j-L]=p[j+1-L]*(j+1)/md;
        for(int j=mode+1;j<=H;j++)p[j-L]=p[j-1-L]*md/j;
        double d=0.;
        for(double a:p){ensure(a>=0.&&a<2.,"mass");d+=a;}
        for(double &a:p)a=a/d*(1.+1.e-9)+1.e-120;
        prepare(L-mode-stride*256,H-mode+stride*256);
        double s1=0.,s2=0.;
        for(int k=-256;k<=256;k++){
            int offset=mode+k*stride;
            I Y=h*offset-mu*x;
            if(abs(k)==256)ensure(k<0?Y.b<-28.:Y.a>28.,"quadrature tails");
            if(Y.b< -28.||Y.a>28.)continue;
            double a[6]={};
            auto accum=[&](int j,const Col& g){
                for(int b=0;b<6;b++)a[b]+=g[b]*p[j-L];
            };
            for(int j=L;j<min(offset,H+1);++j)accum(j,neg[offset-j]);
            for(int j=max(L,offset);j<=H;++j)accum(j,pos[j-offset]);
            for(double &x:a){x=x*(1.+1.e-10)+1.e-40;ensure(x>0.&&x<4.,"kernel integral");}
            double A=a[0],B=a[1],C=a[2],D=a[5],G=a[3],J=a[4];
            double u=m.b,v=n.b;
            double f=eupper(Y.a)*h.b*stride*q*.5;
            for(int j=0;j<r-3;j++)f*=A;
            s1+=f*q*D*(2.*C*A+(r-1.)*B*B)*A;
            s2+=f*(2.*u*u*D*C*A*A+2.*u*v*r*J*B*C*A+v*v*G*(2.*r*C*C*A+r*(r-2.)*C*B*B));
        }
        double bound=max(s1,s2)*(1.+.00011)+1.e-7;
        ensure(bound>0.&&bound<20.,"reference");
        return int(bound*den)+2;
    }
};
int main(){
    ensure(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53,"binary64");
    int q,x,b,s;
    map<array<int,3>,Kernel> cache;
    while(scanf("%d%d%d%d",&q,&x,&b,&s)==4){
        array<int,3>v={q,x,b};
        if(cache.size()>52)cache.clear();
        auto k=cache.try_emplace(v,q,x,b).first;
        printf("%d\n",k->second.evaluate(s));fflush(stdout);
    }
}
