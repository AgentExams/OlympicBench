import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "triathlon_sprint"

    def reset(self, meta):
        self.g = G1StandingHelper(meta)
        self.lo = np.array(meta['action_low'])
        self.hi = np.array(meta['action_high'])
        self.n = 0
        self.stage = -1

    def act(self, obs):
        a = self.g.stand_action.copy()
        t = float(obs['stage_time'][0])
        stage = np.argmax(obs['stage'])
        if stage != self.stage:
            self.stage = stage
            self.n = 0
        q = obs["joint_pos"]
        x,y,z = obs["torso_pos"]
        self.n += 1
        if stage == 0:
            # Streamline both arms and flutter kick. Correct the heading with waist roll.
            for side, s in enumerate([1,-1]):
                phase = 2*np.pi*4*t
                a[6*side:6*side+6] = [s*1.5*np.sin(phase)-.23,0,0,.45+s*.8*np.cos(phase),.5,0]
                j = 15+side*14
                a[j:j+4] = [-3.06,s*.17,0,1.45]
            w,b,c,d = obs['root_quat']
            heading = 2*(c*d-w*b)
            a[13] = np.clip(-.52*heading-.18*y,-.18,.18) if t>1.6 else 0
        if stage==1:
            # Predict the pedal direction half a control interval ahead.
            p=obs["crank_angle"][0]+.01*obs["crank_vel"][0]
            roll,yaw,v=obs["bike_state"]
            rate=obs['bike_roll_rate'][0]
            steer=obs['steer_angle'][0]
            if self.n==1:
                self.l=0.
            # Subtract steering-induced roll rate before closing the balance loop.
            self.l=.6*self.l+.4*(rate-.75*v*steer)
            speed=max(v,1.6)
            u = np.clip((-(23*roll+4.7*self.l)/speed**2+1.4*yaw/speed+.43*y/speed**2)*.8,-.36,.36)
            for i,s in enumerate((1,-1)):
                j=i*6
                # Project a tangential pedal force onto hip and knee rotation.
                sn,cs=s*np.sin(p),s*np.cos(p)
                h,k=q[j],q[j+3]
                a[j:j+6] = [h+2.55*((.42+.112*sn)*sn+(.17+.112*cs)*cs),0,0,
                             k+.68*np.sin(p+i*np.pi-h-k-.2),-h-k-.2,0]
                a[15+i*14:19+i*14] = [-.47+u*s,.13*s,.035*s,.24]
            a[14]=.09
        if stage==2:
            w,b,c,d=obs["root_quat"]
            r,p,yaw=2*b,2*c,2*d
            dr,dp,dy=obs["root_angvel"]
            vx,vy,vz=obs["root_linvel"]
            t=.02*(self.n-1)
            if self.n==1:
                self.vx=self.vy=0.
            self.vx=.76*self.vx+.24*vx
            self.vy=.76*self.vy+.24*vy
            blend=min(t/.18,1)
            tilt=.075*blend
            # Filter the pelvis velocity to guide the next foot placement.
            step=np.clip(.26*self.vx-.163,-.09,.32)
            lat=np.clip(.45*(self.vy-.5*yaw*self.vx)+.14*y,-.13,.13)
            for i,s in enumerate([1,-1]):
                j=i*6
                f=(t/.4+.5*i)%1
                u=(f-.5)*2
                k=.23*blend+.52*max(0,np.sin(np.pi*u))
                # Balance on the stance leg, then progressively move the free leg.
                h=q[j]+.48*(p-tilt)+.062*dp+.022*self.vx
                l=.72*q[j+1]+.69*r+.077*dr
                if f>=.5:
                    mix=min(u*2.6,1.)
                    h=(1-mix)*h+mix*(-.5*k-p-step-.04*np.sin(np.pi*u)+.22*yaw*s)
                    l=(1-mix)*l+mix*(lat-r-.018*s)
                ankle=-q[j]-q[j+3]-p
                a[j:j+6]=[h,l,(-.12*yaw if .55<f<.94 else .85*yaw+.08*dy),k,
                           ankle+np.clip(.34*(p-tilt)+.025*dp-.04,-.16,.16),
                           -q[j+1]-r+.35*r+.02*dr]
                a[16+14*i]=.46*s
        return np.clip(a,self.lo,self.hi)
