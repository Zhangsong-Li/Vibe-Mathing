// Mesh comparison for the tilted diagonal field (Appendix R).
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
using namespace std;
void check(bool x,int j=0){if(!x){fprintf(stderr,"tilted mesh verification failed at %d\n",j);exit(2);}}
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
constexpr int Q=6,M=160;
constexpr double den=1.e8;
using Mat=array<array<double,Q>,Q>;
struct E{double m1,m2,m3,a,prod;};
struct Row{double coef;E e[M+1];};
struct Ker{double f[M+1][4];};

struct Mesh{
 int q,m,h,high,modeGrid;
 int num[M+1],denom[M+1],code[4*M+1];
 void insert(int n,int d){
    check(m<M&&0<=n&&n<=d&&d<=4*M,24);
    num[++m]=n;denom[m]=d;
    code[n]=m;
 }
 I x,delta,B,A[M+1],cc;
 int J,stride;
 vector<Ker> pos,neg;
 vector<Row> mesh;
 void setup(int q_,int m_,int X,int b,int C){
    q=q_;h=abs(m_);
    modeGrid=m_<0;
    check(2<=h&&h<=38,24);
    m=-1;
    high=h/2;
    for(int j=0;j<=4*h;j++){
        if(j%4==0||(modeGrid&&((j%2==0&&(j<=4*high||(4*h-4*high<=j&&j<=4*h-2*high)))||
                                 j<=2*high||j>=4*h-2*high)))
            insert(j,4*h);
        else code[j]=-1;
    }
    check(5<=q&&q<=Q&&2<=m&&m<=M&&2000000<=X&&X<=88000000&&0<=b&&b<=83000000&&2000000<=C&&C<=93000000,25);
    x=I(X)/den;B=I(b)/den;cc=I(C)/den;
    for(int i=0;i<=m;i++){
        A[i]=1.+B/(q-1.)*(1.-I(q*num[i])/denom[i]);
        check(A[i].a>.169&&A[i].b<1.216,26);
    }
    I h=0.;
    for(int i=440;i>=1;--i)h=x*(h+1./I(i));
    h=h+I(0.,1.e-21);
    J=max(1,int(h.b/.39)+1);
    stride=max(1,int(.39/h.b));
    delta=h/J;
    check(stride<=20&&1<=J&&J<=6&&(stride*delta).a>=.18&&(stride*delta).b<=.4,27);
    pos.clear();neg.clear();
 }
 Ker ker(int j){
    Ker out{};
    I l=delta*j;
    if(l.a>=10.5)return out;
    if(l.b<=-126.){
        for(int i=0;i<=m;i++)out.f[i][0]=1.;
        return out;
    }
    I t=exponential(l);
    check(t.b<=37000.,28);
    for(int i=0;i<=m;i++){
        I u=t*A[i],v=cc*u;
        if(((1.-cc)*u).a>=175.)continue;
        I R=u.a>=650.?I(0.):exponential(0.-u);
        out.f[i][0]=mid(R);
        out.f[i][1]=mid(R*t);
        out.f[i][2]=mid(R*t*t);
        I a=cc*A[i],b;
        if(v.a>=.35){
            I h=exponential((cc-1.)*u);
            b=2.*(h-(1.+v)*R)/a/a;
        }else{
            b=1.;
            for(int j=24;j>=3;j--)b=1.+b*v/j;
            b=(b+I(0.,1.e-30))*R*t*t;
        }
        out.f[i][3]=mid(b);
    }
    return out;
 }
 void weights(int S){
    check(S>=16000000&&S<=154000000,29);
    I mu=I(S)/den*(q-x)/x/x;
    int mode=int(mu.a);
    check(1.<=mu.a&&mu.b<=24000.&&mu.b<=mode+2.,30);
    int w=int(16.*sqrt(mu.b)+155.);
    check((w-2.)*(w-2.)>=up(256.*up(mu.b+(w-2.)/3.))+1.,31);
    int L=max(0,mode-w),H=mode+w;
    check(H-L<6000,32);
    vector<I> p(H-L+1);
    p[mode-L]=1.;
    for(int j=mode-1;j>=L;j--)p[j-L]=(p[j+1-L]*(j+1))/mu;
    for(int j=mode+1;j<=H;j++)p[j-L]=(p[j-1-L]*mu)/j;
    I sum=0.;
    for(I v:p)sum=sum+v;
    vector<double> mass;
    for(I v:p)mass.push_back(mid(v/sum));
    I off=(mode*J)*delta-mu*x;
    I step=stride*delta;
    int low=int((-34.-off.b)/step.a)-1,high=int((34.-off.a)/step.a)+1;
    check((off+low*step).b<=-34.&&(off+high*step).a>=34.&&low>=-300&&high<=300,33);
    int last=high*stride+(mode-L)*J,first=low*stride+(mode-H)*J;
    while((int)pos.size()<=last)pos.push_back(ker((int)pos.size()));
    while((int)neg.size()<=-first)neg.push_back(ker(-(int)neg.size()));
    mesh.clear();mesh.reserve(high-low+1);
    for(int j=low;j<=high;j++){
        I y=off+j*step;
        check(-35.<=y.a&&y.b<=35.,34);
        Ker s{};
        for(int i=L;i<=H;i++){
            int k=j*stride+(mode-i)*J;
            const Ker &u=k>=0?pos[k]:neg[-k];
            double v=mass[i-L];
            for(int a=0;a<=m;a++)for(int r=0;r<4;r++)s.f[a][r]+=v*u.f[a][r];
        }
        Row row;
        row.coef=mid(.5*q*step*exponential(0.-y));
        for(int a=0;a<=m;a++){
            double v=s.f[a][0]+1.e-40,l=(s.f[a][1]+1.e-40)/v,r=(s.f[a][2]+1.e-40)/v;
            double w=(s.f[a][3]+1.e-40)/v;
            check(9.e-41<=v&&v<1.001&&l>0.&&r>0.&&w>0.&&l<38000.&&r<1.5e9&&w<5.e43&&l*v<3.&&r*v<20.&&w*v<4000.,35);
            row.e[a]={l,r,w,mid(A[a]),v};
        }
        mesh.push_back(row);
    }
 }
 double top=0.,worst=0.;
 int count=0;
 int z[Q];
 // Check a proposed generalized eigenvalue with outward-rounded Schur complements.
 bool accept(const Mat &X,const double*d,double eps,double val){
    I R[Q][Q];
    int k=q-1;
    for(int i=0;i<k;i++)for(int j=i;j<k;j++)
        R[i][j]=I(val)*d[k]-eps+I(X[i][k])+X[j][k]-X[i][j]-X[k][k]+(i==j?I(val)*d[i]-eps:I(0.));
    for(int i=0;i<k;i++){
        if(R[i][i].a<=1.e-12)return false;
        for(int j=i+1;j<k;j++)for(int l=j;l<k;l++)R[j][l]=R[j][l]-R[i][j]*R[i][l]/R[i][i];
    }
    return true;
 }
 void calc(double c){
    Mat X{};
    double err=0.;
    for(const Row &row:mesh){
        double P=row.coef,C=0.,G=0.,F=0.,S=0.,R=0.,T=0.,L=0.,Gw=0.,Tv=0.;
        double u[Q],v[Q],w[Q],a[Q],B[Q],D[Q];
        for(int i=0;i<q;i++){
            E e=row.e[z[i]];
            u[i]=e.m1;v[i]=e.m2;w[i]=e.m3;a[i]=e.a;
            double t=a[i]*u[i];
            P*=e.prod;
            C+=t;F+=t*t;
            B[i]=a[i]*w[i];Gw+=a[i]*B[i];G+=a[i]*a[i]*v[i];
            D[i]=a[i]*v[i]-t*u[i];
            S+=B[i];R+=t*u[i]+a[i]*v[i];T+=w[i];L+=u[i];Tv+=v[i];
        }
        double H=G-F+C*C;
        for(int i=0;i<q;i++){
            X[i][i]+=P*(w[i]*H+v[i]*Gw-2.*B[i]*(C*u[i]+D[i]));
            for(int j=i+1;j<q;j++){
                X[i][j]+=P*(Gw*u[i]*u[j]-C*(B[i]*u[j]+B[j]*u[i])-B[i]*D[j]-B[j]*D[i]);
            }
        }
        err+=P*((G+F+C*C)*T+Gw*Tv+2.*S*(C*L+R)+Gw*L*L);
    }
    double eps=err*4.e-7+4.e-7;
    check(eps>0.&&eps<.1&&isfinite(eps),37);
    worst=max(worst,eps);
    double d[Q];
    I t=q*B/(q-1.+B);
    int n=active,k=num[z[0]]/(4*h/n);
    check(num[z[0]]%(4*h/n)==0,45);
    I u=t/(n-t*min(n,1+k));
    I factor=1.+(3.+u)*u*u/4.;
    for(int i=0;i<q;i++){
        int l=num[z[i]]/(4*h/n);
        check(num[z[i]]%(4*h/n)==0&&0<=l&&l<=k,47);
        I e=cc/(n-cc*min(n,l+1));
        d[i]=(1./(1.-cc*l/n)/(1.+e*e/4.)/factor).a;
        for(int h=i;h<q;h++)check(abs(X[i][h])<1.e3,38);
    }
    count++;
    // Update global upper bound by certified bisection.
    if(top>0.&&accept(X,d,eps,top))return;
    double l=top,r=10.;
    for(int k=0;k<18;k++){
        double s=(l+r)*.5;
        if(accept(X,d,eps,s))r=s;else l=s;
    }
    check(accept(X,d,eps,r),39);
    top=r;
 }
 int active;
 void all(int i,int n,int largest,double c){
    if(i==q){if(n==0)calc(c);return;}
    for(int j=min(n,largest);j>=0&&j*(q-i)>=n;j--){
        z[i]=code[j*(4*h/active)];check(0<=z[i]&&z[i]<=m,46);
        all(i+1,n-j,j,c);
    }
 }
 int run(int S,int C){
    check(0<=C&&C<=100000000,40);
    cc=I(C)/den;weights(S);
    top=worst=0.;count=0;
    active=h;
    if(!modeGrid)all(0,h,h,C/den);
    else{
        all(0,h,h-high,C/den);
        for(int t:{2,4}){
            active=t*h;
            for(int j=active-2*high;j<=(t==2?active-high:active);j++){
                z[0]=code[j*(4/t)];check(0<=z[0]&&z[0]<=m,48);
                all(1,active-j,j,C/den);
            }
        }
    }
    check(count>0&&top>0.,41);
    return int(up(top*den/(1.-1.e-5)))+3;
 }
};
int main(){
    check(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53);
    Mesh z;
    int q,m,x,b,s,c,Q0=-1,M0=-1,X=-1,B=-1,C=-1;
    while(scanf("%d%d%d%d%d%d",&q,&m,&x,&b,&s,&c)==6){
        if(Q0!=q||M0!=m||X!=x||B!=b||C!=c){
            z.setup(q,m,x,b,c);C=c;
            Q0=q;M0=m;X=x;B=b;
        }
        int val=z.run(s,c);
        printf("%d %d %.9g\n",val,z.count,z.worst);fflush(stdout);
    }
}
