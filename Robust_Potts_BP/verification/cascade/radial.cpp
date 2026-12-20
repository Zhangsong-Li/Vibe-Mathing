#include "double.hpp"
// Upper bound on E sum P_i(1-P_i)/(1-aP_i) in a reference experiment.
using D=Mesh2::Arr<1>;
int main(){
    check(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53);
    int t,s,u,r,a0,b0,n;
    while(scanf("%d%d%d%d%d%d%d",&t,&s,&u,&r,&a0,&b0,&n)==7){
        check(0<n&&n<=20&&0<a0&&a0<=b0&&b0<=100000000,64);
        Mesh2 m;
        m.init(t,s,u,r,.31,41.);
        vector<D> R,W;
        m.calc<1>(1.,R);
        for(int j=0;j<n;j++){
            int x;check(scanf("%d",&x)==1&&100<=x&&x<=980,65);
            I a=I(x)/1000,c=I(a0)/b0;
            I A=1.-a*((1.-c)/q);
            I y=a*c/A;
            m.calc<1>(1.-y,W);
            double d=0.;
            for(int i=0;i<int(R.size());i++)
                d+=m.w[i]*R[i][0]*R[i][0]*R[i][0]*R[i][1]*W[i][1];
            I e=I(1.000002)*(q-1.)*d+1.e-10;
            I v=1.-((q+y+(1.-e)*y*y/(1.-y))/A-q-a)*(1.-a)/a/a;
            check(v.a>0.&&v.b<2.,66);
            printf("%lld ",(long long)ceil(up(v.b*den)));
        }
        puts("");fflush(stdout);
    }
}
