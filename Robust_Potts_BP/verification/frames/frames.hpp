/* Computation of conditional Gram bounds for equivariant estimators.
   The numerical subspace search supplies arbitrary multipliers. Its accuracy
   does not enter the proof. The two moment bounds are checked independently. */
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include <chrono>
namespace est {
using namespace std;
inline void require(bool b,const char *why){if(!b){fprintf(stderr,"verification failed: %s\n",why);exit(2);}}
constexpr int K=4, D=K*(K+2), H=488;
struct Frame {
    int n=0;
    double c[H]={},a[H]={};
    void add(double u,double v){
        require(n<H&&u>=0&&u<=1&&v>0&&v<1,"invalid vector");
        if(u>1.e-13){c[n]=u;a[n]=v;++n;}
    }
    double response()const{double x=0;for(int i=0;i<n;i++)x+=c[i]*c[i];return x;}
};
template<int N>struct Square {
    double y[N][N];
    auto& operator[](int i){return y[i];}
    const auto& operator[](int i)const{return y[i];}
    void reset(int n){
        for(int i=0;i<n;i++)fill_n(y[i],n,0.);
    }
};
using Sq=Square<K>;
using Big=Square<D>;
struct Weights {
    double a[K][H];
    auto& operator[](int i){return a[i];}
    const auto& operator[](int i)const{return a[i];}
};
// Floating point numerical search.
template<int N>
bool cholesky(Square<N>&A,int n) {
    for(int i=0;i<n;i++){
        for(int j=0;j<=i;j++){
            double a=A[i][j];
            for(int k=0;k<j;k++)a-=A[i][k]*A[j][k];
            if(j!=i) A[i][j]=a/A[j][j];
            else if(!(a>1.e-24))return false;
            else A[i][i]=sqrt(a);
        }
    }
    return true;
}
inline void solve(Big&M,double*r,int n){
    for(int i=0;i<n;i++){
        double z=r[i];for(int k=0;k<i;k++)z-=M[i][k]*r[k];r[i]=z/M[i][i];
    }
    for(int i=n;i-->0;){
        r[i]/=M[i][i];
        for(int k=0;k<i;k++)r[k]-=M[i][k]*r[i];
    }
}
inline void jacobi(Sq&A,Sq&V,int n) {
    V.reset(n);for(int i=0;i<n;i++)V[i][i]=1.;
    for(int iter=0;iter<13;iter++){
        bool again=false;
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
            const double w=A[i][j];
            if(abs(w)<=2.e-17)continue;
            double slope=(A[j][j]-A[i][i])/(2.*w);
            double t=copysign(1./(abs(slope)+sqrt(1.+slope*slope)),slope);
            double c=1./sqrt(1.+t*t),s=t*c;
            for(int k=0;k<n;k++){
                double v=V[i][k],u=V[j][k];
                V[i][k]=c*v-s*u;V[j][k]=s*v+c*u;
                if(k!=i&&k!=j){
                    double a=A[i][k],b=A[j][k];
                    A[k][i]=A[i][k]=c*a-s*b;A[k][j]=A[j][k]=s*a+c*b;
                }
            }
            A[i][i]-=t*w;A[j][j]+=t*w;A[i][j]=A[j][i]=0.;again=true;
        }
        if(!again)break;
    }
}
inline int congr(const Sq&A,const Sq&B,Sq&V,int n) {
    // Modified orthogonalization in A+B, then diagonalize A.
    int m=0;
    Sq F,G,C,R;
    F.reset(n);G.reset(n);
    for(int i=0;i<n;i++){
        double x=A[i][i]+B[i][i];if(!(x>1.e-23))continue;
        fill_n(F[m],n,0.);F[m][i]=1./sqrt(x);
        for(int j=0;j<m;j++){
            double t=G[j][i]*F[m][i];
            for(int k=0;k<i;k++)F[m][k]-=t*F[j][k];
        }
        double v=0.;
        for(int j=0;j<n;j++){
            double t=0.;for(int k=0;k<=i;k++)t+=(A[j][k]+B[j][k])*F[m][k];
            G[m][j]=t;v+=t*F[m][j];
        }
        if(!(v>2.e-10))continue;
        v=1./sqrt(v);for(int j=0;j<n;j++){F[m][j]*=v;G[m][j]*=v;}m++;
    }
    for(int i=0;i<m;i++)for(int j=0;j<=i;j++){
        double s=0.;for(int h=0;h<n;h++){double z=0.;for(int k=0;k<n;k++)z+=A[h][k]*F[i][k];s+=F[j][h]*z;}
        C[i][j]=C[j][i]=s;
    }
    jacobi(C,R,m);
    for(int i=0;i<m;i++)for(int j=0;j<n;j++){
        double s=0.;for(int k=0;k<m;k++)s+=R[i][k]*F[k][j];V[i][j]=s;
    }
    return m;
}
inline double norm1(const double* a,int n){double v=0.;for(int i=0;i<n;i++)v+=abs(a[i]);return v;}
inline double dot(const double*a,const double*b,int n){
    double s=0;for(int i=0;i<n;i++)s+=a[i]*b[i];return s;
}
inline void apply(const Sq&V,Weights&U,int m,int n,int d){
    for(int j=0;j<d;j++){
        double t[K]={};
        for(int k=0;k<n;k++)for(int i=0;i<m;i++)t[i]+=U[k][j]*V[i][k];
        for(int i=0;i<m;i++)U[i][j]=t[i];
    }
}
inline void proj(Sq&C,const Big&A,const Weights&U,int m,int n) {
    for(int i=0;i<m;i++){
        double p[D];for(int k=0;k<n;k++)p[k]=dot(A[k],U[i],n);
        for(int j=0;j<=i;j++)C[i][j]=C[j][i]=dot(p,U[j],n);
    }
}
inline void positive(Sq&F,Sq&G,Sq&E,int n){
    Sq V;jacobi(E,V,n);F.reset(n);G.reset(n);
    for(int i=0;i<n;i++)for(int j=0;j<n;j++){
        double x=sqrt(abs(E[i][i]))*V[i][j];
        if(E[i][i]>0)F[i][j]=x;else G[i][j]=x;
    }
}
inline double crossnorm(const Sq& F,int i,int j,int n){
    double p=0.;for(int k=0;k<n;k++)p+=F[k][i]*F[k][j];return p;
}
inline double plusrow(const Sq& F,int i,int n){
    double p=0.;for(int k=0;k<n;k++)p+=abs(F[k][i]);return p;
}
struct FrameBuilder{
    double t[K]={.045,.27,1.65,10.};
    double x; // upper bound on 1/(q-2)
    double ell; // lower bound
    int k=K;
    int depth=2;
    unsigned long long calls=0,rows=0;
    // Validate an entry by dividing by an upper bound on the two
    // nonnegative moments. The normalized means are set by rescaling.
    void push(Frame& out,double mean,double A,double B) {
        require(isfinite(mean)&&isfinite(A)&&isfinite(B)&&A>=0.&&B>=0.,"moments");
        if(mean<1.e-12||A+B<1.e-14)return;
        double a=clamp(A/(A+B),1.e-10,1.-1.e-10);
        double z=min(a/max(A,1.e-100),(1.-a)/max(B,1.e-100));
        double c=min(1.,sqrt(z)*mean*(1.-1.e-12));
        require(c>=0.&&c<=1.&&a>0.&&a<1.&&c*c*A<=mean*mean*a*(1.-1.e-13)
            && c*c*B<=mean*mean*(1.-a)*(1.-1.e-13),"normalization");
        out.add(c,a);
    }
    // For a general (at most 24-dimensional) space. Components of the
    // response and the three raw moment matrices are bounded by one,
    // with entrywise input errors at most 'err'.
    Frame reduce(int n,const double *w,const Big&A,const Big&B,const Big*other,double err){
        ++calls;
        Weights U;
        Big L;
        int m=0;
        for(int i=0;i<k;i++){
            if(m==n)break;
            for(int j=0;j<n;j++){
                for(int h=0;h<=j;h++)L[j][h]=A[j][h]*t[i]+B[j][h];
                L[j][j]+=1.e-14;U[m][j]=w[j];
            }
            if(!cholesky(L,n))continue;
            solve(L,U[m],n);m++;
        }
        Sq Z,Y,R0,D0,P,F,G;
        if(m==0)return {};
        // First normalize the rows before computing a positive upper envelope.
        proj(Z,A,U,m,n);proj(Y,B,U,m,n);
        int r=congr(Z,Y,P,m);
        apply(P,U,r,m,n);m=r;
        int e=m;
        if(other){
            proj(Z,A,U,m,n);proj(Y,B,U,m,n);proj(R0,*other,U,m,n);
            for(int i=0;i<m;i++)for(int j=0;j<m;j++)D0[i][j]=R0[i][j]-Y[i][j];
            positive(F,G,D0,m);
            for(int i=0;i<m;i++)for(int j=0;j<m;j++)Y[i][j]+=crossnorm(F,i,j,m);
            r=congr(Z,Y,P,m);
            apply(P,U,r,m,n);
            Sq f,g;
            for(int i=0;i<e;i++)for(int j=0;j<r;j++){
                double z=0.,v=0.;for(int h=0;h<m;h++){z+=F[i][h]*P[j][h];v+=G[i][h]*P[j][h];}
                f[i][j]=z;g[i][j]=v;
            }
            m=r;
            for(int i=0;i<e;i++)for(int j=0;j<m;j++){F[i][j]=f[i][j];G[i][j]=g[i][j];}
        }
        // Everything above was just to pick the real multipliers U,F,G.
        // Re-evaluate both projected Grams and bound the off diagonals.
        Frame out;
        double u[K],f[K]={},g[K]={},a[K]={},b[K]={},b0[K]={},y[K]={};
        proj(Z,A,U,m,n);proj(Y,B,U,m,n);
        if(other)proj(R0,*other,U,m,n);
        for(int i=0;i<m;i++){
            u[i]=norm1(U[i],n)+1.;
            y[i]=abs(dot(w,U[i],n))-(err+4.e-14)*u[i];
            if(other){
                f[i]=plusrow(F,i,e)+1.;
                g[i]=plusrow(G,i,e)+1.;
            }
            require(u[i]<=1.e9&&f[i]<=1.e9&&g[i]<=1.e9,"large coefficients");
        }
        for(int i=0;i<m;i++){
            for(int j=0;j<m;j++){
                double w0=(err+4.e-14)*u[i]*u[j];
                a[i]+=abs(Z[i][j])+w0;
                if(other){
                    b[i]+=abs(Y[i][j]+crossnorm(F,i,j,e))+w0+4.e-14*f[i]*f[j];
                    b0[i]+=abs(R0[i][j]+crossnorm(G,i,j,e))+w0+4.e-14*g[i]*g[j];
                }else b[i]+=abs(Y[i][j])+w0;
            }
        }
        for(int i=0;i<m;i++)
            push(out,y[i],a[i]*(1.+1.e-13),max(b0[i],b[i])*(1.+1.e-13));
        rows+=m;
        return out;
    }
    // Diagonal union of observation spaces, with exact dimension-independent
    // power bounds. Mixing weights have already been included in c.
    Frame compact(const Frame& in) {
        const int n=in.n;
        if(n<=k)return in;
        Weights U;
        Sq Z,Y,P;
        for(int i=0;i<k;i++){
            for(int j=0;j<n;j++)U[i][j]=in.c[j]/(1.+(t[i]-1.)*in.a[j]);
            for(int j=0;j<=i;j++){
                double a=0.,b=0.;
                for(int h=0;h<n;h++){
                    double v=U[i][h]*U[j][h];
                    a+=v*in.a[h];b+=v*(1.-in.a[h]);
                }
                Z[i][j]=Z[j][i]=a;Y[i][j]=Y[j][i]=b;
            }
        }
        Frame out;
        int m=congr(Z,Y,P,k);
        apply(P,U,m,k,n);
        double v[K]={},w[K]={};
        for(int i=0;i<m;i++){
            for(int j=0;j<=i;j++){
                double a=0.,b=0.,p=1.;
                for(int h=0;h<n;h++){
                    double u=U[i][h]*U[j][h];
                    a+=u*in.a[h];b+=u*(1.-in.a[h]);p+=abs(u);
                }
                v[i]+=abs(a)+p*2.e-13;w[i]+=abs(b)+p*2.e-13;
                if(j!=i){v[j]+=abs(a)+p*2.e-13;w[j]+=abs(b)+p*2.e-13;}
                require(p<1.e30,"large sum");
            }
        }
        for(int i=0;i<m;i++){
            double p=norm1(U[i],n)+1.;
            require(p<=1.e9,"large transform");
            push(out,abs(dot(U[i],in.c,n))-2.e-13*p,
                   v[i]*(1.+1.e-13),w[i]*(1.+1.e-13));
        }
        return out;
    }
    Frame pair(const Frame&E,const Frame&J){
        int a=E.n,b=J.n,n=a+b+a*b;
        if(!a)return J;
        if(!b)return E;
        require(a<=K&&b<=K&&n<=D&&ell>=0.&&x>=ell&&x<=.05,"pair dimensions");
        Big A,B,C;A.reset(n);B.reset(n);C.reset(n);
        double w[D];
        for(int i=0;i<a;i++){
            w[i]=E.c[i];A[i][i]=E.a[i];B[i][i]=C[i][i]=1.-E.a[i];
        }
        for(int j=0;j<b;j++){
            int v=a+j;
            w[v]=J.c[j];A[v][v]=J.a[j];B[v][v]=C[v][v]=1.-J.a[j];
            for(int i=0;i<a;i++){
                int u=a+b+i*b+j;
                double p=E.a[i],q=J.a[j];
                double g=(1.-p)*(1.-q),z=p*(1.-q)+q*(1.-p);
                A[i][v]=A[v][i]=w[u]=w[i]*w[v];
                A[i][u]=A[u][i]=p*w[v];A[v][u]=A[u][v]=q*w[i];
                A[u][u]=p*q+x*x*x*g;
                for(int f=0;f<2;f++){
                    auto& M=f?C:B;
                    double l=f?ell:x;
                    M[i][u]=M[u][i]=-l*(1.-p)*w[v];M[v][u]=M[u][v]=-l*(1.-q)*w[i];
                    M[u][u]=l*l*z+l*(1.+l-2.*l*l)*g;
                }
            }
        }
        return reduce(n,w,A,B,ell!=x?&C:nullptr,3.e-15);
    }
    // Entries m[h] are E z^h, where z is the observed correlation.
    Frame edge(const Frame&E,const double* m,int d,double err) {
        Big A,B; double w[D]; int n=E.n*d;
        require(d>0&&d<=5&&n<=D&&err>=1.e-14&&err<1.e-6,"edge bounds");
        A.reset(n);B.reset(n);
        double xi=x/(1.+x),tau=1./(1.+ell);
        for(int i=0;i<E.n;i++)for(int j=0;j<d;j++){
            int u=i*d+j;
            w[u]=E.c[i]*m[j+2];
            for(int k=0;k<d;k++){
                int v=i*d+k;
                double y=m[j+k+3],z=m[j+k+2]-y;
                A[u][v]=y*E.a[i]+xi*z;
                B[u][v]=y*(1.-E.a[i])+tau*z;
            }
        }
        return reduce(n,w,A,B,nullptr,err);
    }
};
}
