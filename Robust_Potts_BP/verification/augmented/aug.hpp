#pragma once
#include "base.hpp"
// Bounds including the projection on all invariant scalar estimators.
struct Aug {
    int k=4;
    double t[K]={.09,.52,2.5,14.,32.};
    double ell=0.,x=.03;
    bool extra=true;
    unsigned long long calls=0,rows=0;
    struct Reduction {
        int m;
        Weights U;
        Sq A,B,B0,F,G,X,Z;
        double u[K],z[K],e[K],f[K]={},g[K]={};
        void init(const Big&M,const Big&N,const Big*L,const double*w,int n,int k,const double*t,double err){
            Big R;
            m=0;
            for(int j=0;j<k&&m<n;j++){
                for(int i=0;i<n;i++){
                    for(int p=0;p<=i;p++)R[i][p]=M[i][p]*t[j]+N[i][p];
                    R[i][i]+=2.e-14;
                    U[m][i]=w[i];
                }
                if(cholesky(R,n)){solve(R,U[m],n);m++;}
            }
            if(!m)return;
            proj(A,M,U,m,n);proj(B,N,U,m,n);
            Sq P;
            int d=congr(A,B,P,m);apply(P,U,d,m,n);m=d;
            if(!m)return;
            if(L){
                proj(A,M,U,m,n);proj(B,N,U,m,n);proj(B0,*L,U,m,n);
                for(int i=0;i<m;i++)for(int j=0;j<m;j++)X[i][j]=B0[i][j]-B[i][j];
                positive(F,G,X,m);
                for(int i=0;i<m;i++)for(int j=0;j<m;j++)B[i][j]+=crossnorm(F,i,j,m);
                d=congr(A,B,P,m);apply(P,U,d,m,n);
                Sq pf,pg;
                for(int i=0;i<m;i++)for(int j=0;j<d;j++){
                    double a=0,b=0;
                    for(int h=0;h<m;h++){a+=F[i][h]*P[j][h];b+=G[i][h]*P[j][h];}
                    pf[i][j]=a;pg[i][j]=b;
                }
                // Keep padding rows for the validation step.
                for(int i=0;i<m;i++)for(int j=0;j<d;j++){F[i][j]=pf[i][j];G[i][j]=pg[i][j];}
                for(int j=0;j<d;j++){
                    f[j]=1.+plusrow(F,j,m);g[j]=1.+plusrow(G,j,m);
                    require(f[j]<1.e6&&g[j]<1.e6,"endpoint factors");
                }
                const int h=m;m=d;
                proj(B0,*L,U,m,n);
                for(int i=0;i<m;i++)for(int j=0;j<m;j++){
                    B0[i][j]+=crossnorm(G,i,j,h);
                    B[i][j]=crossnorm(F,i,j,h);
                }
            }
            // Validate at the chosen multipliers.
            proj(A,M,U,m,n);Sq T;proj(T,N,U,m,n);
            for(int i=0;i<m;i++){
                u[i]=norm1(U[i],n)+1.;
                z[i]=dot(U[i],w,n);e[i]=(err+1.e-13)*u[i];
                require(u[i]<=1.e8&&abs(z[i])<4.,"compression size");
                for(int j=0;j<m;j++)B[i][j]=L?B[i][j]+T[i][j]:T[i][j];
            }
            if(!L)for(int i=0;i<m;i++)for(int j=0;j<m;j++)B0[i][j]=B[i][j];
            for(int i=0;i<m;i++)for(int j=0;j<m;j++){
                double e0=(err+1.e-13)*u[i]*u[j];
                B[i][j]=abs(B[i][j])+e0+1.e-13*f[i]*f[j];
                B0[i][j]=abs(B0[i][j])+e0+1.e-13*g[i]*g[j];
                Z[i][j]=e0;
            }
        }
        Frame finish(Sq& errX){
            Frame out;
            if(!m)return out;
            // Trial factor for the invariant projection less the mean.
            Sq P,W;
            for(int i=0;i<m;i++)for(int j=0;j<m;j++)W[i][j]=X[i][j]-z[i]*z[j];
            Sq Q;jacobi(W,Q,m);
            for(int j=0;j<m;j++){
                double t=sqrt(max(0.,W[j][j]));
                for(int i=0;i<m;i++)P[i][j]=Q[j][i]*t;
            }
            double wa[K]={};bool use[K]={};
            for(int i=0;i<m;i++){
                double zi=abs(z[i]);
                use[i]=zi>max(1.e-9,12.*e[i]);
                if(use[i]){
                    wa[i]=e[i]/zi+2.e-14;
                    require(norm1(P[i],m)<30.,"factor magnitude");
                }
            }
            for(int i=0;i<m;i++)if(use[i]){
                double a=0,d=0,b=0,g0=0;
                for(int j=0;j<m;j++)if(use[j]){
                    double h=dot(P[i],P[j],m)+z[i]*z[j];
                    double hh=abs(z[i]*z[j]);
                    for(int u=0;u<m;u++)hh+=abs(P[i][u]*P[j][u]);
                    double err=2.*(wa[i]+wa[j]+2.e-13)*(hh+1.e-13);
                    a+=abs(A[i][j])+Z[i][j];d+=abs(A[i][j]-X[i][j]+h)+Z[i][j]+errX[i][j]+err+5.e-14*(1.+abs(A[i][j])+abs(X[i][j]));
                    b+=B[i][j];g0+=B0[i][j];
                }
                a=max(a,d)*(1.+2.e-12)+1.e-15;b=max(b,g0)*(1.+2.e-12)+1.e-15;
                if(a+b>=1.e14)continue;
                double v=clamp(a/(a+b),1.e-9,1.-1.e-9);
                double ma=abs(z[i])-e[i];
                double c=min(1.,(1.-1.e-11)*sqrt(min(v/a,(1.-v)/b))*ma);
                if(c<1.e-12)continue;
                require(c*c*a<=(1.-1.e-12)*v*ma*ma&&c*c*b<=(1.-1.e-12)*(1.-v)*ma*ma,"renormalization");
                int h=out.n;
                for(int r=0;r<m;r++)out.F[r][h]=c*P[i][r]/z[i];
                out.add(c,v);
            }
            // F has up to K rows regardless of n. Rotation or removal of
            // zero rows does not change the maintained Gram matrix.
            return out;
        }
    };
    Frame edge(const Frame& E,const double*m,int d,double err){
        ++calls;
        int n=E.n*d;
        require(n<=D&&d<=5&&d>0&&err<=1.e-7,"edge size");
        if(!n)return {};
        Big A,B,C;
        double w[D];
        A.reset(n);B.reset(n);
        for(int i=0;i<E.n;i++){
            for(int a=0;a<d;a++){
                int h=i*d+a;
                w[h]=E.c[i]*m[a+2];
                for(int b=0;b<d;b++){
                    int j=i*d+b;
                    double y=m[a+b+3],z=m[a+b+2]-y;
                    A[h][j]=y*E.a[i]+x/(1.+x)*z;
                    B[h][j]=y*(1.-E.a[i])+z/(1.+ell);
                }
            }
            for(int j=0;j<E.n;j++){
                double y=E.c[i]*E.c[j]+crossnormF(E,i,j);
                for(int a=0;a<d;a++)for(int b=0;b<d;b++){
                    C[i*d+a][j*d+b]=m[a+b+4]*y;
                }
            }
        }
        Reduction R;
        R.init(A,B,nullptr,w,n,k,t,err);
        Sq errX;proj(R.X,C,R.U,R.m,n);
        for(int i=0;i<R.m;i++)for(int j=0;j<R.m;j++)errX[i][j]=(1.e-13+err)*R.u[i]*R.u[j];
        rows+=R.m;
        return R.finish(errX);
    }
    static double crossnormF(const Frame&E,int i,int j){
        double z=0;
        for(int l=0;l<K;l++)z+=E.F[l][i]*E.F[l][j];
        return z;
    }
    Frame mix(const Frame* list,int n,const double*p){
        ++calls;
        int h=0;
        Weights U;
        double c[H],a[H];
        for(int z=0;z<n;z++){
            const auto &E=list[z];
            for(int j=0;j<E.n;j++){
                require(h<H,"mixture size");
                c[h]=E.c[j]*p[z];a[h++]=E.a[j];
            }
        }
        if(!h)return {};
        Sq A,B,P;
        for(int i=0;i<k;i++){
            for(int r=0;r<h;r++)U[i][r]=c[r]/(1.+(t[i]-1.)*a[r]);
            for(int j=0;j<=i;j++){
                double b=0,d=0;
                for(int r=0;r<h;r++){
                    double w=U[i][r]*U[j][r];b+=w*a[r];d+=w*(1.-a[r]);
                }
                A[i][j]=A[j][i]=b;B[i][j]=B[j][i]=d;
            }
        }
        int m=congr(A,B,P,k);
        apply(P,U,m,k,h);
        Reduction R;R.m=m;
        Sq errX;
        // Compute X by summing local scalar projections on each group.
        double Q[K][H+123]={};int offset=0;
        for(int z=0;z<n;z++){
            const auto&E=list[z];
            for(int j=0;j<E.n;j++){
                for(int i=0;i<m;i++){
                    double v=U[i][offset+j];
                    for(int r=0;r<=K;r++)Q[i][z*(K+1)+r]+=v*E.cross(r,j);
                }
            }
            offset+=E.n;
        }
        for(int i=0;i<m;i++){
            R.z[i]=dot(U[i],c,h);R.u[i]=1.+norm1(U[i],h);
            R.e[i]=3.e-13*R.u[i];
            require(R.u[i]<1.e8&&abs(R.z[i])<4.,"mixing size");
            for(int j=0;j<=i;j++){
                double a0=0,b0=0,s=1.;
                for(int r=0;r<h;r++){
                    double v=U[i][r]*U[j][r];
                    a0+=v*a[r];b0+=v*(1.-a[r]);s+=abs(v);
                }
                double y=dot(Q[i],Q[j],n*(K+1));
                R.A[i][j]=R.A[j][i]=a0;
                R.X[i][j]=R.X[j][i]=y;
                R.B[i][j]=R.B[j][i]=R.B0[i][j]=R.B0[j][i]=abs(b0)+s*3.e-13;
                R.Z[i][j]=R.Z[j][i]=s*3.e-13;
                errX[i][j]=errX[j][i]=4.e-13*R.u[i]*R.u[j];
            }
        }
        rows+=m;
        return R.finish(errX);
    }
    Frame pair(const Frame&E,const Frame&J) {
        if(!E.n)return J;if(!J.n)return E;
        require(ell>=0.&&x>=ell&&x<=.05,"alphabet range");
        ++calls;
        int a=E.n,b=J.n;
        constexpr int Fmax=(K+1)*(K+1);
        int f=1;
        for(int l=0;l<K;l++){
            for(int i=0;i<E.n;i++)if(E.F[l][i]!=0.)f=l+2;
            for(int j=0;j<J.n;j++)if(J.F[l][j]!=0.)f=l+2;
        }
        int ff=f*f;
        int k1=a*f,k2=k1+f*b,ab=a*b,n=k2+ab;
        require(n<=D,"product size");
        Big A,B,C;A.reset(n);B.reset(n);C.reset(n);
        double w[D]={};
        for(int i=0;i<a;i++){
            w[i*f]=E.c[i];
            for(int j=0;j<f;j++){
                int h=i*f+j;A[h][h]=E.a[i];B[h][h]=C[h][h]=1.-E.a[i];
            }
        }
        for(int i=0;i<b;i++){
            w[k1+i]=J.c[i];
            for(int j=0;j<f;j++){
                int h=k1+j*b+i;A[h][h]=J.a[i];B[h][h]=C[h][h]=1.-J.a[i];
            }
        }
        double z[K*K];double phi[K*K][Fmax];int u=0;
        for(int i=0;i<a;i++)for(int j=0;j<b;j++,u++){
            int h=k2+u;
            double p=E.a[i],q=J.a[j],g=(1.-p)*(1.-q),r=p*(1.-q)+(1.-p)*q;
            A[h][h]=p*q+x*x*x*g;
            B[h][h]=x*x*r+x*(1.+x-2.*x*x)*g;
            C[h][h]=ell*ell*r+ell*(1.+ell-2.*ell*ell)*g;
            z[u]=g;
            w[h]=E.c[i]*J.c[j];
            for(int l=0;l<f;l++){
                int c=i*f+l,d=k1+l*b+j;
                double y=E.cross(l,i),v=J.cross(l,j);
                A[c][h]=A[h][c]=p*v; A[d][h]=A[h][d]=q*y;
                B[c][h]=B[h][c]=-x*(1.-p)*v;B[d][h]=B[h][d]=-x*(1.-q)*y;
                C[c][h]=C[h][c]=-ell*(1.-p)*v;C[d][h]=C[h][d]=-ell*(1.-q)*y;
                for(int r0=0;r0<f;r0++){
                    int e=k1+r0*b+j;
                    double c0=v*E.cross(r0,i);
                    A[c][e]=A[e][c]=c0;
                    phi[u][r0*f+l]=c0;
                }
            }
        }
        Reduction R;
        R.init(A,B,ell==x?nullptr:&C,w,n,k,t,1.e-14);
        int m=R.m;
        if(!m)return {};
        // Orthogonal projection on products of scalar lists, followed
        // by regression on dot products residualized against those lists.
        double h[K][Fmax]={};
        for(int g=0;g<m;g++){
            auto &v=R.U[g];
            for(int p=0;p<f;p++)for(int r=0;r<f;r++){
                int e=p*f+r;
                for(int i=0;i<a;i++)h[g][e]+=E.cross(p,i)*v[i*f+r];
                for(int j=0;j<b;j++)h[g][e]+=J.cross(r,j)*v[k1+p*b+j];
                for(int l=0;l<ab;l++)h[g][e]+=phi[l][e]*v[k2+l];
            }
        }
        Square<K*K> L,F;
        double H0[K][K*K],W[K][K*K]={},sz[K]={};
        for(int l=0;l<ab;l++){
            double p=E.a[l/b],q=J.a[l%b];
            for(int j=0;j<=l;j++){
                double z0=(l==j?p*q+x*z[l]:0.)-dot(phi[l],phi[j],ff);
                L[l][j]=L[j][l]=F[l][j]=z0;
            }
            F[l][l]+=1.e-11;
            for(int g=0;g<m;g++){
                auto &v=R.U[g];
                double y=(p*q-x*x*z[l])*v[k2+l];
                for(int j=0;j<f;j++)y+=p*J.cross(j,l%b)*v[l/b*f+j]+q*E.cross(j,l/b)*v[k1+j*b+l%b];
                H0[g][l]=y-dot(h[g],phi[l],ff);
            }
        }
        if(extra&&cholesky(F,ab)){
            for(int j=0;j<m;j++){
                copy_n(H0[j],ab,W[j]);
                solve(F,W[j],ab);
                if(norm1(W[j],ab)>1.e5)fill_n(W[j],ab,0.);
                sz[j]=norm1(W[j],ab);
            }
        }
        double bound=ell>=.5*x?x*ell*(x-ell):x*x*x*.25;
        Sq errX;
        for(int i=0;i<m;i++){
            double s[K*K];
            for(int h0=0;h0<ab;h0++)s[h0]=dot(L[h0],W[i],ab);
            for(int j=0;j<=i;j++){
                double d=dot(h[i],h[j],ff)+dot(H0[i],W[j],ab)+dot(H0[j],W[i],ab)-dot(s,W[j],ab);
                for(int u=0;u<ab;u++)d-=bound*R.U[i][k2+u]*R.U[j][k2+u]*z[u];
                R.X[i][j]=R.X[j][i]=d;
                errX[i][j]=errX[j][i]=4.e-12*(R.u[i]+sz[i])*(R.u[j]+sz[j]);
            }
        }
        rows+=m;
        return R.finish(errX);
    }
};
}
