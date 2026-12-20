#include "domain.hpp"
using namespace est;
using Clock=chrono::steady_clock;
struct Survey{
    Trial t;
    Clock::time_point start=Clock::now();
    int ok=0,failed=0,miss=0,plim=0,maxnit=0,split=0,skipped=0;
    double scale=1.,rate=1.;
    double time()const{return chrono::duration<double>(Clock::now()-start).count();}
    void show(double w){
        printf("through %.9g ok %d outside %d splits %d attempts %d gaps %d steps %d depth %d sec %.2f\n",w,ok,skipped,split,failed+ok,miss,maxnit,plim,time());
        fflush(stdout);
    }
    void visit(Cell z){
        auto [a,b,u,v,l]=z;
        Model M(z);
        if(M.skip){++skipped;return;}
        double h=(b-a)/max(1.e-14,b); if(b<=.00390625)h=(b-a)*.75;
        double r=(v-u)/v;
        double f=1.-v;
        double tol=scale*(.005+.22*f);double goal=rate*(.014+.38*f);
        double x=h/tol,y=r/goal;
        bool tried=false;
        if(max(x,y)<=1.1){
            tried=true;
            if(t.run(M,500)){
                maxnit=max(maxnit,t.nit);
                plim=max(plim,l);
                ok++;
                return;
            }
            failed++;
        }
        if(l>=36){
            fprintf(stderr,"unresolved %.12g %.12g %.12g %.12g step %d score %.7g resp %.7g\n",a,b,u,v,t.nit,t.peak,t.response);
            if(++miss>=3)exit(3);
            return;
        }
        ++split;
        if(x>(tried?y*.85:y)){
            double w=(a+b)*.5;
            require(a<w&&w<b,"radial subdivision");
            visit({a,w,u,v,l+1});visit({w,b,u,v,l+1});
        } else {
            double w=(u+v)*.5;
            require(u<w&&w<v,"channel subdivision");
            visit({a,b,w,v,l+1});visit({a,b,u,w,l+1});
        }
    }
};
int main(){
    require(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53
        &&numeric_limits<double>::round_style==round_to_nearest,"binary64");
    Survey S;
    S.t.ell=0.;S.t.x=hi(1./94.);
    for(double l=0.,h=.00390625;l<72.;l=h,h=min(72.,2.*l)){
        S.visit({l,h,.03125,1.});S.show(h);
    }
    printf("products and edge projections %llu\n",S.t.calls);
    require(S.miss==0,"parameter gap");
}
