from math import sin, atan2, asin, pi
import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper

def sat(x,a,b):
    return min(max(x,a),b)

class SubmittedPolicy(AthletePolicy):
    name="Strider"

    def reset(self, meta):
        self.a=G1StandingHelper(meta).stand_action
        self.lo=meta['action_low']
        self.hi=meta['action_high']
        self.i=0
        self.vx=self.vy=0.
        self.heading=0.
        self.turn=0.

    def act(self, o) -> np.ndarray:
        a=self.a.copy()
        a[16]=1.22
        a[30]=-1.22
        if not o['gun_fired'][0]:
            return a
        i=self.i
        self.i+=1
        x,y,z=o['root_pos']
        u,v,w=o['root_linvel']
        r,p,h=o['root_angvel']
        A,B,C,D=o['root_quat']
        R=atan2(2*(A*B+C*D),1-2*(B*B+C*C))
        P=asin(sat(2*(A*C-B*D),-1,1))
        H=atan2(2*(A*D+B*C),1-2*(C*C+D*D))
        q=o['joint_pos']
        d=o['joint_vel']

        # Remove part of the pelvis oscillation caused by limb motion.
        vx=u+.105*p+.16*d[14]-.041*(d[0]+d[6])-.008*(d[3]+d[9])-.017*(d[15]+d[29])
        vy=v-.12*r-.16*d[13]+.035*(d[1]+d[7])
        self.vx+=.32*(vx-self.vx)
        self.vy+=.30*(vy-self.vy)

        # Alternate the two legs every 180 ms. Keep the actual initial
        # angles for continuous swing and an estimate of stance travel.
        n=9
        step=i//n
        sw=step%2
        f=(i%n+1)/n
        l=6*sw
        t=6-l
        s=1-2*sw
        if i%n==0:
            self.base=q[t]+.48*q[t+3]+(P-.06), q[t+1]+R
            self.start=q[l]+.48*q[l+3], q[l+1],q[l+3]
        speed=sat(.36+.115*step,0,1.48)
        tilt=.06

        # Dampen sustained yaw drift, ignoring small movements each step.
        self.heading+=.18*(H-self.heading)
        self.turn+=.17*(h-self.turn)
        weight=sat((abs(self.heading)-.046)/.055,0.,1.)
        steer=.55*H+weight*sat(.078*self.turn-.17*H,-.085,.085)

        # Place the swing foot based on forward speed and lane error.
        dx=sat(.095*self.vx+.116*(self.vx-speed)+.045*(P-tilt)-.008,-.104,.34)
        dy=sat(.195*self.vy+.36*y-.04*R,-.067,.067)+s*.083
        ang=-(dx+H*dy+.10*P)/.64-tilt-.18*(P-tilt)
        side=(dy-H*dx-s*.119)/.59-.96*R
        end=.425+sat(.075*self.vx+.45*s*R,-.09,.14)
        g=min(1,f*1.08)
        m=g*g*(3-2*g)
        knee=self.start[2]*(1-m)+m*end+.455*sin(pi*g)**2
        mid=self.start[0]*(1-m)+ang*m+sat(ang-self.start[0],-.65,.65)*1.65*g*(1-g)-.074*sin(2*pi*g)
        a[l:l+6]=[mid-.48*knee,self.start[1]*(1-m)+side*m+.045*s*sin(pi*g),-steer*m,knee,
                  -mid-.52*knee-tilt,-side-R]

        # Blend feedback at the stance hip with the expected leg sweep.
        # The ankle compensates for shank tilt and pitch rate.
        k=.375-.06*f+.044*sin(pi*f)
        if step==0: k*=f
        a[t]=q[t]+.48*(q[t+3]-k)+sat(1.05*(P-tilt)+.052*p,-.24,.24)+.024*self.vx/.63
        a[t+1]=q[t+1]+sat(1.38*R+.063*r,-.135,.135)-.024*self.vy/.57
        a[t+2]=sat(steer+.02*h,-.16,.16)
        pred=self.base[0]+(f*.18+.015)*self.vx/.64
        a[t]=.52*a[t]+.48*(pred-.48*k+.42*(P-tilt)+.043*p)
        a[t+1]=.35*a[t+1]+.65*(.64*self.base[1]+.022*s+.26*R+.023*r+.15*H)
        a[t+3]=k
        a[t+4]=-q[t]-.5*(k+q[t+3])-tilt+.03*(self.vx-speed)-.024*self.vx+.015*p
        a[t+5]=-q[t+1]
        arm=s*(2*m-1)*min(.18,.138*max(.0,self.vx))
        a[15]=.2+arm
        a[29]=.2-arm
        return np.clip(a,self.lo,self.hi)
