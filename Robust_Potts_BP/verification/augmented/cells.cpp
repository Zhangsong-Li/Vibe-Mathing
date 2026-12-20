#include "trial.hpp"
using namespace est;
using Clock=chrono::steady_clock;
struct Survey{
    Trial t;
    Clock::time_point start=Clock::now();
    int ok=0,failed=0,miss=0,plim=0,maxnit=0,split=0,skipped=0,cap=180;
    double scale=1.,rate=1.;
    double time()const{return chrono::duration<double>(Clock::now()-start).count();}
    void show(double w){
        printf("through %.9g ok %d outside %d splits %d attempts %d gaps %d steps %d depth %d sec %.2f\n",w,ok,skipped,split,failed+ok,miss,maxnit,plim,time());fflush(stdout);
    }
    void visit(Cell z){
        auto [a,b,u,v,l]=z;
        Model M(z);
        if(M.skip){++skipped;return;}
        double h=(b-a)/b;if(b<=.00390625)h=(b-a)*.75;
        double r=(v-u)/v;
        double f=1.-v, g=min(2.,max(1.,a*.19));
        // Heuristics for deciding which comparisons to try.
        double p= (a<.65?.006: a<5.?.004:.006*g);
        double tol=scale*p+min(.33,.34*f);
        double goal=rate*(a<6.?.014:.009*g)+min(.55,.54*f);
        double x=h/tol,y=r/goal;
        bool tried=false;
        if(max(x,y)<=1.2){
            tried=true;
            if(t.run(M,cap)){
                maxnit=max(maxnit,t.nit);plim=max(plim,l);ok++;return;
            }
            failed++;
        }
        if(l>=38){
            fprintf(stderr,"unresolved %.12g %.12g %.12g %.12g step %d score %.7g resp %.7g\n",a,b,u,v,t.nit,t.peak,t.response);
            if(++miss>=3)exit(3);
            return;
        }
        ++split;
        if(x>(tried?y*.92:y)){
            double w=(a+b)*.5;
            require(a<w&&w<b,"radial subdivision");
            visit({a,w,u,v,l+1});visit({w,b,u,v,l+1});
        }else{
            double w=(u+v)*.5;
            require(u<w&&w<v,"channel subdivision");
            visit({a,b,u,w,l+1});visit({a,b,w,v,l+1});
        }
    }
};
void check(int q1,int q2,int k,double scale,double rate,double low=0.,double high=72.){
    printf("Alphabets %d through %d, w in [%g,%g]\n",q1,q2,low,high);fflush(stdout);
    Survey S;
    S.t.ell=lo(1./(q2-2.));S.t.x=hi(1./(q1-2.));
    S.t.setup(k);
    S.scale=scale;
    S.rate=rate;
    for(double l=low,h=min(high,max(.00390625,low*2.));l<high;l=h,h=min(high,2.*l)){
        S.visit({l,h,.03125,1.});S.show(h);
    }
    printf("products and edge projections %llu\n",S.t.calls);
    require(S.miss==0,"parameter gap");
}
int main(){
    require(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53,"binary64");
    check(62,96,3,1.7,1.7);
    check(50,62,3,1.55,1.65);
    check(44,50,4,1.,1.);
    check(40,44,4,.72,.75);
    check(38,39,4,.63,.65);
    check(37,37,4,.6,.62);
    check(36,36,4,.55,.50);
    check(35,35,5,.60,.60,0.,1.);
    check(35,35,5,.48,.42,1.,4.);
    check(35,35,5,.60,.60,4.,72.);
    printf("All augmented tests passed.\n");
}
