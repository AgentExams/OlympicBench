import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper

class SubmittedPolicy(AthletePolicy):
    name = "race_walk_submission"
    def reset(self,meta):
        self.h=G1StandingHelper(meta)
        self.start=None
        self.low=meta['action_low']
        self.high=meta['action_high']
        self.vx=self.vy=0.

    def act(self,obs):
        now=obs["time"].item()
        a=self.h.stand_action.copy()
        a[15]=a[29]=.2
        a[36]=-1.0472
        if self.start is None:
            if not obs["gun_fired"].item(): return a
            self.start=now
        t=now-self.start
        x,y,z=obs["root_pos"]
        _,roll,pitch,yaw=obs["root_quat"]*2
        wx,wy,wz=obs["root_angvel"]
        q=obs["joint_pos"]
        l,r=obs["left_foot_pos"],obs["right_foot_pos"]
        # Include the swing leg and trunk in the horizontal velocity estimate.
        com=np.array([x+.11*pitch,y-.11*roll])+.093*(l[:2]+r[:2]-2*obs["root_pos"][:2])
        if t==0: self.last=com
        dx,dy=(com-self.last)*50
        self.last=com
        self.vx+=.25*(dx-self.vx)
        self.vy+=.25*(dy-self.vy)
        T=.24
        ramp=min(t/.35,1.)
        v=min(1.19,.16+.95*t,max(.23,self.vx+.29))
        ph=(t+.03)/T
        lean=.060*ramp
        fore=np.clip(.105*(self.vx-v)-.025,-.085,.11)*ramp
        side=np.clip(.22*self.vy+.31*y-.10*roll,-.09,.09)*ramp
        for j,sign in [(0,1),(6,-1)]:
            # One cycle per leg. Bring the knee back to extension at transfer.
            p=(ph+j/6)%2
            s=p-1
            swing=max(0,np.sin(np.pi*s))
            traj=-.55*np.cos(np.pi*p)*.54+.45*(p-.5 if p<1 else .5-s+np.sin(2*np.pi*s)/np.pi)
            k=(.17+.56*swing**1.25)*min(1,t/.17)
            beta=(v*T*traj-fore)/.65
            hroll=(side-sign*.022*ramp-yaw*v*T*.38)/.63
            stance=min(1,max(0,min(p+.06,1.06-p)*6)) if p<1.5 else max(0,(p-1.94)*6)
            # Stance hip feedback stabilizes the trunk. Blend into the
            # prescribed swing arc as weight shifts onto the opposite foot.
            b0=q[j]+.53*q[j+3]
            hip=b0+.043*self.vx/.65+.78*(pitch-lean)+.048*wy
            hr=q[j+1]+.6*roll+.035*wx-.03*self.vy/.63
            target=beta-(.55*pitch+.45*lean)-sign*yaw*.14
            hip=target+stance*(hip-target)
            hr=(hroll-.85*roll)+stance*np.clip(hr-hroll+.85*roll,-.15,.15)
            ankle=-(b0+pitch)-.03*self.vx/.65+np.clip(.24*(self.vx-v)+.38*(pitch-lean)+.026*wy,-.067,.13)
            rot=(-.05*stance-.87*(1-stance))*yaw+.012*wz*stance
            a[j:j+6]=[hip-.53*k,hr,rot,k,
                      -.47*k+stance*ankle-(1-stance)*beta,-hr-roll+stance*(.47*roll+.02*wx)]
            a[15+14*(j//6)]=.2-v*T*traj*1.1
        return np.clip(a,self.low,self.high)
