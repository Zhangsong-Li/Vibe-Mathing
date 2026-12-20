// Mesh comparison on a sum of the Euclidean and Fisher quadratic forms.
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
using namespace std;
void check(bool x,int j=0){if(!x){fprintf(stderr,"mixed field mesh verification failed at %d\n",j);exit(2);}}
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
constexpr int Q=8,M=25;
constexpr double den=1.e8;
using Mat=array<array<double,Q>,Q>;
struct E{double m1,m2,a,prod;};
struct Row{double coef;E e[M+1];};
struct Ker{double f[M+1][3];};

struct Mesh{
 int q,m;
 I x,delta,B,A[M+1],cc;
 int J,stride;
 vector<Ker> pos,neg;
 vector<Row> mesh;
 void setup(int q_,int m_,int X,int b){
    q=q_;m=m_;
    check(5<=q&&q<=Q&&2<=m&&m<=M&&5000000<=X&&X<=73000000&&0<=b&&b<=70000000,25);
    x=I(X)/den;B=I(b)/den;
    for(int i=0;i<=m;i++){
        A[i]=1.+B/(q-1.)*(1.-I(q*i)/m);
        check(A[i].a>.299&&A[i].b<1.18,26);
    }
    I h=0.;
    for(int i=150;i>=1;--i)h=x*(h+1./I(i));
    h=h+I(0.,1.e-21);
    J=max(1,int(h.b/.39)+1);
    stride=max(1,int(.39/h.b));
    delta=h/J;
    check(stride<=8&&1<=J&&J<=4&&(stride*delta).a>=.18&&(stride*delta).b<=.4,27);
    pos.clear();neg.clear();
 }
 Ker ker(int j){
    Ker out{};
    I l=delta*j;
    if(l.a>=6.41)return out;
    if(l.b<=-126.){
        for(int i=0;i<=m;i++)out.f[i][0]=1.;
        return out;
    }
    I t=exponential(l);
    check(t.b<=610.,28);
    for(int i=0;i<=m;i++){
        I R=exponential((0.-t)*A[i]);
        out.f[i][0]=mid(R);
        out.f[i][1]=mid(R*t);
        out.f[i][2]=mid(R*t*t);
    }
    return out;
 }
 void weights(int S){
    check(S>=20000000&&S<=151000000,29);
    I mu=I(S)/den*(q-x)/x/x;
    int mode=int(mu.a);
    check(1.<=mu.a&&mu.b<=5000.&&mu.b<=mode+2.,30);
    int w=int(16.*sqrt(mu.b)+155.);
    check((w-2.)*(w-2.)>=up(256.*up(mu.b+(w-2.)/3.))+1.,31);
    int L=max(0,mode-w),H=mode+w;
    check(H-L<3000,32);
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
    int low=int((-29.-off.b)/step.a)-1,high=int((29.-off.a)/step.a)+1;
    check((off+low*step).b<=-29.&&(off+high*step).a>=29.&&low>=-300&&high<=300,33);
    int last=high*stride+(mode-L)*J,first=low*stride+(mode-H)*J;
    while((int)pos.size()<=last)pos.push_back(ker((int)pos.size()));
    while((int)neg.size()<=-first)neg.push_back(ker(-(int)neg.size()));
    mesh.clear();mesh.reserve(high-low+1);
    for(int j=low;j<=high;j++){
        I y=off+j*step;
        check(-30.<=y.a&&y.b<=30.,34);
        Ker s{};
        for(int i=L;i<=H;i++){
            int k=j*stride+(mode-i)*J;
            const Ker &u=k>=0?pos[k]:neg[-k];
            double v=mass[i-L];
            for(int a=0;a<=m;a++)for(int r=0;r<3;r++)s.f[a][r]+=v*u.f[a][r];
        }
        Row row;
        row.coef=mid(.5*q*step*exponential(0.-y));
        for(int a=0;a<=m;a++){
            double v=s.f[a][0]+1.e-39,l=(s.f[a][1]+1.e-39)/v,r=(s.f[a][2]+1.e-39)/v;
            check(9.e-40<=v&&v<1.001&&l>0.&&r>0.&&l<620.&&r<390000.&&l*v<2.&&r*v<7.,35);
            row.e[a]={l,r,mid(A[a]),v};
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
        double P=row.coef,C=0.,G=0.,F=0.,S=0.,R=0.,T=0.,L=0.;
        double u[Q],v[Q],a[Q],B[Q],D[Q];
        for(int i=0;i<q;i++){
            E e=row.e[z[i]];
            u[i]=e.m1;v[i]=e.m2;a[i]=e.a;
            double t=a[i]*u[i];
            P*=e.prod;
            C+=t;F+=t*t;
            B[i]=a[i]*v[i];G+=a[i]*B[i];
            D[i]=B[i]-t*u[i];
            S+=B[i];R+=t*u[i];T+=v[i];L+=u[i];
        }
        double H=G-F+C*C;
        for(int i=0;i<q;i++){
            X[i][i]+=P*(v[i]*(H+G)-2.*B[i]*(C*u[i]+D[i])+2.*c*u[i]*(C/a[i]-u[i]));
            for(int j=i+1;j<q;j++){
                X[i][j]+=P*((G-2.*c)*u[i]*u[j]-C*(B[i]*u[j]+B[j]*u[i])-B[i]*D[j]-B[j]*D[i]);
            }
        }
        err+=P*((2.*G+F+C*C)*T+2.*S*(C*L+S+R)+G*L*L+2.*c*L*(4.*C+L));
    }
    double eps=err*4.e-7+1.e-7;
    check(eps>0.&&eps<.1&&isfinite(eps),37);
    worst=max(worst,eps);
    double d[Q];
    for(int i=0;i<q;i++){
        int j=m-z[i];
        I k=j==0?I(2.5):1./(j+1./I(4*j));
        d[i]=(1.+cc*m*k).a;
        for(int h=i;h<q;h++)check(abs(X[i][h])<1.e3,38);
    }
    count++;
    // Update global upper bound by certified bisection.
    if(top>0.&&accept(X,d,eps,top))return;
    double l=top,r=6.;
    for(int k=0;k<18;k++){
        double s=(l+r)*.5;
        if(accept(X,d,eps,s))r=s;else l=s;
    }
    check(accept(X,d,eps,r),39);
    top=r;
 }
 void all(int i,int n,int largest,double c){
    if(i==q){if(n==0)calc(c);return;}
    for(int j=min(n,largest);j>=0&&j*(q-i)>=n;j--){
        z[i]=j;
        all(i+1,n-j,j,c);
    }
 }
 int run(int S,int C){
    check(0<=C&&C<=100000000,40);
    cc=I(C)/den;weights(S);
    top=worst=0.;count=0;
    all(0,m,m,C/den);
    check(count>0&&top>0.,41);
    return int(up(top*den/(1.-1.e-5)))+3;
 }
};
int main(){
    check(numeric_limits<double>::is_iec559&&numeric_limits<double>::digits==53);
    Mesh z;
    int q,m,x,b,s,c,Q0=-1,M0=-1,X=-1,B=-1;
    while(scanf("%d%d%d%d%d%d",&q,&m,&x,&b,&s,&c)==6){
        if(Q0!=q||M0!=m||X!=x||B!=b){
            z.setup(q,m,x,b);
            Q0=q;M0=m;X=x;B=b;
        }
        int val=z.run(s,c);
        printf("%d %d %.9g\n",val,z.count,z.worst);fflush(stdout);
    }
}
