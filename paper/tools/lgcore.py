import numpy as np
from scipy.linalg import solve_discrete_lyapunov as dlyap, solve_discrete_are as dare
h=0.1
def A_of(mu,kap=1.0):
    return np.array([[1-kap*h*h, h*(1-mu*h)],[-kap*h, 1-mu*h]])
def Q_of(sw):
    return sw**2*np.array([[h*h,h],[h,1.0]])
C=np.array([[1.0,0.0]])
def stat(A,Q): return dlyap(A,Q)
def kalman(A,Q,R):
    # steady-state predictive covariance P (prior), filter covariance S (posterior)
    P=dare(A.T,C.T,Q,R)
    K=P@C.T@np.linalg.inv(C@P@C.T+R)
    S=(np.eye(2)-K@C)@P
    return P,S,K
def r2_from(Sig_s,Err): return 1-np.diag(Err)/np.diag(Sig_s)
def window_r2(A,Q,R,L):
    # best linear readout of s_t from o_{t-L+1..t}; exact via stationary covariances
    Ss=stat(A,Q)
    # cov(s_t, s_{t-j}) = A^j Ss
    n=L
    Cov_oo=np.zeros((n,n)); Cov_so=np.zeros((2,n))
    for i in range(n):
        for j in range(n):
            # o_{t-i}, o_{t-j}; cov(s_{t-i},s_{t-j}) = A^{j-i}Ss if j>=i ... careful: cov(s_{t-i}, s_{t-j}) with i<j: s_{t-i}=A^{j-i}s_{t-j}+noise
            if i<=j: Cij=np.linalg.matrix_power(A,j-i)@Ss
            else: Cij=(np.linalg.matrix_power(A,i-j)@Ss).T
            Cov_oo[i,j]=(C@Cij@C.T)[0,0]+(R[0,0] if i==j else 0)
        Cov_so[:,i]=(np.linalg.matrix_power(A,i)@Ss@C.T)[:,0]
    Err=Ss-Cov_so@np.linalg.solve(Cov_oo,Cov_so.T)
    return r2_from(Ss,Err)
