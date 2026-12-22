# SPDX-License-Identifier: GPL-3.0-or-later
"""用作者公开的模型果蝇核对学习程序，10 组随机初始输出权重。"""
import json,numpy as np,scipy.io as s,m0
r=s.loadmat(m0.R+'Data_submitted_fly_wNoise11.mat'); X=r['PNtrials'].reshape(24,-1); g=np.zeros(100,bool); g[r['classAction1'].ravel()-1]=True
lr=json.load(open('m0_lr.json')); a=r['APLgains'][0]
for m,W,t,al in (('homog','thisW_HomogModel','thetaH_Ftheta',a[1]),('random','thisW','thetaS',a[0]),('whomeo','thisW_ActivityBasedComp','theta_comp2',a[2]),('thomeo','thisW_Kennedy','theta_Activity_homeo',a[4])):
    A=r[W].T@X; Y=np.maximum(A-al*A.sum(0)-r[t],0)
    v=np.array([m0.learn(Y,g,np.random.default_rng(i).random((2000,2)),[lr[m]])[0] for i in range(10)]); print('作者的果蝇',m,'C=10,1:',v.mean(0).round(3))
