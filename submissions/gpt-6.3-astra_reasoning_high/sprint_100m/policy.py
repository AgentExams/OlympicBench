import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper
from math import sin,cos,atan2,asin

class SubmittedPolicy(AthletePolicy):
    """Alternating support with feedback on body tilt, speed and lane position."""

    name="Strider"

    def reset(self, meta):
        self.h=G1StandingHelper(meta)
        self.i=0
        self.u=self.v=0
        self.last=None
        self.ends=[None,None]

    def act(self, obs):
        a=self.h.stand_action.copy()
        b,x,y,z=obs['root_quat']
        p=asin(2*(b*y-x*z))
        r=atan2(2*(b*x+y*z),1-2*(x*x+y*y))
        w=atan2(2*(b*z+x*y),1-2*(z*z+y*y))
        X,Y,Z=obs["root_pos"]
        q=obs["joint_pos"]
        if obs["gun_fired"][0]:self.i+=1
        i=self.i
        t=obs['time'][0]
        # Track a point above the pelvis to reduce the effect of hip sway.
        xx=X+.14*p+.14*q[14]
        yy=Y-.14*r-.14*q[13]
        if self.last is not None:
            self.u=.72*self.u+.28*(xx-self.last[0])*50
            self.v=.72*self.v+.28*(yy-self.last[1])*50
        self.last=xx,yy
        u,v=self.u,self.v
        # Crouch before the gun and bring the arms into running position.
        ready=min(1,(t+.02)/.24)
        a[14]=.10*ready
        a[18]=a[32]=1.28-.53*ready
        a[15]=a[29]=.2*ready
        if not i:
            K=.88*ready
            a[:6]=a[6:12]=[-K*.5,0,0,K,-K*.5-.035*ready,0]
        else:
            # Eight control ticks per support phase, half a cycle apart.
            step=8
            speed=np.clip(u,-.6,2.8)
            corr=np.clip(.14*(u-1.59),-.102,.10)
            lat=np.clip(.27*v+.38*yy,-.16,.16)
            for n,side in enumerate([1,-1]):
                j=(i-1+step*n)%(step*2)
                foot=obs[['left_foot_pos','right_foot_pos'][n]]
                dx=foot[0]-X
                dy=foot[1]-Y
                if j==step or self.ends[n] is None:
                    self.ends[n]=(dx,dy)
                # Continue from the support point
                tx=dx-.042*speed
                ty=dy-.032*v
                lift=0
                pe=p-.085+.82*(q[14]-.10)
                pc=.87*(p-.075)+.57*(q[14]-.10)
                pred=.014+corr+(.08-.02*j-.03)*speed
                tx=.93*tx+.07*pred
                tx=np.clip(tx,-.162,.20)
                rc=.51*r+.38*q[13]
                wc=.34*w
                D=.74*q[n*6+2]+.16*w
                if j>=step:
                    # Lead the swing horizontally to account for actuator lag.
                    zeta=(j-step+1.5)/step
                    b=min(1,zeta)
                    s=min(1,(j-step+2.6)/step)
                    blend=s*s*(3-2*s)
                    lift=.055*sin(b*3.14159)**2
                    x0,y0=self.ends[n]
                    x0=max(x0,-.168)
                    x1=-.005+corr+.13*speed+.68*pe
                    y1=side*.095+lat
                    tx=x0*(1-blend)+x1*blend-.28*speed*s*(1-s)*(1-2*s)+.025*speed*sin(b*3.14159)
                    ty=y0*(1-blend)+y1*blend
                    pc=p-.076
                    rc=.62*r
                    wc=.4*w
                    D=-.84*w
                # Resolve the foot target in the hip frame and solve the
                # two-link leg, then compensate ankle tilt and swing the arm.
                tx+=.10*(p-pc)+.118*side*(w-wc)
                ty-=.70*(r-rc)+.118*side+(w-wc)*tx
                L=.562-lift
                K=2*np.arccos(np.clip((L*L+tx*tx+ty*ty)**.5/.605,.4,.998))
                H=-atan2(tx,L)-p+pc
                B=atan2(ty+.30*sin(K)*D,L-.095)
                G=-(r-rc)-B*cos(H-.5*K)-D*sin(H-.5*K)
                A=-.5*K-H-p+pc+.17*pe
                off=n*6
                a[off:off+6]=[H-.5*K,B,D,K,A,G]
                a[15+14*n]+=1.45*tx
        return a.clip(self.h.low,self.h.high)
