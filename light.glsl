//! screen
out vec2 uv;
void main(){uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0,1);}
//! util
float hash21(vec2 p){
 vec3 a=fract(p.xyx*vec3(.1031,.11369,.13787));a+=dot(a,a.yzx+19.19);return fract((a.x+a.y)*a.z);
}
float hash11(float p){p=fract(p*.1031);p*=p+33.33;p*=p+p;return fract(p);}
vec3 ember=vec3(1.,.038,.006);
vec3 linen=vec3(1.,.853,.60);
vec3 air=vec3(.0037,.0045,.008);
//! unit
in vec3 p,n,orig,a,b,c;
in vec4 ink;
in float kind;
uniform mat4 vp;
uniform float time,metal;
out vec3 world,pos,normal,dim;
flat out vec3 axis;
flat out vec4 pigment;
flat out float id;
void main(){
 mat3 M=mat3(a,b,c);
 world=orig+M*p*.5;
 if(kind>5.5 && kind<7.5 && time>12.15){
    // Align one turn of the scroll and its conductor in perspective. The other
    // turns keep their exponential falloff. Every lit surface has physical depth.
    float lock=smoothstep(12.15,13.98,time);
    float arc=100.*fract(kind)-.125;
    if(arc>-.03){
       float angularRadius=22.12*(78.+arc*1.01)/81.6;
       float k=angularRadius/(26.*exp(-arc/12.56637061));
       world.xy*=mix(1.,k,lock*(1.-smoothstep(6.15,8.43,arc)));
    }else{
       world.y+=6.23*lock;
       world.x*=mix(1.,.674,lock);
    }
 }
 if(kind>11.5 && kind<13.5){
    float shatter=smoothstep(26.,28.6,time);
    world.xy*=1.+.16*shatter;
 }
 if(kind>7.5 && kind<9.5 && metal>0.){
    world.xy+=orig.xy*(.91*metal+.073*metal*max(.0,orig.z));
 }

 gl_Position=vp*vec4(world,1.);
 dim=vec3(length(a),length(b),length(c));
 pos=p*.5;
 axis=abs(n);
 normal=normalize(M*n);
 pigment=ink;id=kind;
}
//! lightwell
uniform vec2 res;
uniform vec4 sourceA,sourceB,sheetLight;
// The lamps are projected from their actual 3D centres. An expanding circular front
// travels out of each contact. The second exposure follows the first at a lower intensity.
float spill(vec2 p,vec4 lamp){
    vec2 d = p-lamp.xy;
    float u=length(d);
    float halo=exp(-.178*u*u);
    float wave=smoothstep(.41,1.02,lamp.w)*(1.-smoothstep(3.25,3.979,lamp.w));
    float ring=exp(-2.06*pow(abs(u-lamp.w),2.))*exp(-.05*u*u)*wave;
    float trace=exp(-.85*abs(d.y-.218*d.x)-.26*abs(d.x));
    return lamp.z*(.71*halo+.673*ring+.351*trace);
}
float impression(float tier){
    vec2 p=(gl_FragCoord.xy/res-.5)*vec2(16.,9.);
    float lit=min(1.,spill(p,sourceA)+spill(p,sourceB));
    if(tier>1.5){
        float lamp=.56+.23*sin(.85*p.y+sheetLight.z+.5*p.x)+.38*lit;
        return sheetLight.y*clamp(lamp,.21,1.);
    }
    return sheetLight.x*(.012+.988*lit);
}
//! surface
/*utils*/
/*lightwell*/
in vec3 world,pos,normal,dim;
flat in vec3 axis;
flat in vec4 pigment;
flat in float id;
out vec4 frag;
uniform float time,city,ignite,veil,metal,alarm,drive;
uniform vec2 press;
uniform vec3 eye;
float at(float x,float a,float b){return smoothstep(a,b,x);}
void main(){
 vec3 v=eye-world;
 float dist=length(v);
 vec3 view=v/dist;
 vec3 n=normal;
 float lam=max(0.,dot(n,normalize(vec3(-.57,.65,.55))));
 float cool=max(0.,dot(n,normalize(vec3(.23,-.34,.8))));
 float warm=max(0.,dot(n,normalize(vec3(.63,.16,.24))));
 vec3 spec=normalize(vec3(-.58,.63,.62));
 float gloss=pow(max(0.,dot(reflect(-view,n),spec)),20.);
 vec2 t=axis.x>.5?pos.yz:axis.y>.5?pos.xz:pos.xy;
 vec2 dim2=axis.x>.5?dim.yz:axis.y>.5?dim.xz:dim.xy;
 vec2 tex=(t+.5)*dim2;
 vec2 df=(.5-abs(t))/max(fwidth(t),vec2(1e-6));
 float edge=1.-smoothstep(.23,1.15,min(df.x,df.y));
 float edgeScale=clamp(.1/max(max(fwidth(t.x),fwidth(t.y)),.001),0.,1.);
 vec3 base=pigment.rgb;
 float lum=pigment.a;
 float u=dot(world.xy,vec2(.816,.578));
 float pulse=exp(-pow(abs((u+157.)/31.-(time-15.1)*1.62),2.));
 vec3 color=base*(.055+.325*lam+.14*cool+.28*warm*ember+lum*.77);
 color+=vec3(.25,.203,.147)*gloss*(.33+lum*.36);
 color+=edge*edgeScale*(base*.36+vec3(.018));
 float fog=1.-exp(-dist*.00073);
 if(id>4.5 && id<5.5) color=base*lum;
 if(id>16.5) {
    float gain=impression(id-16.);
    if(gain < .0004)discard;
    vec3 c=base*lum*gain;
    vec2 rel=gl_FragCoord.xy/res-.5;rel.x*=1.78;
    vec3 daylight=vec3(.788,.699,.539)*(1.-.14*length(rel));
    vec3 shadow=daylight*(1.-clamp(1.264*gain,0.,.86));
    vec3 light=c+vec3(.004,.0045,.007)*min(1.,sheetLight.w);
    frag=vec4(mix(light,shadow,max(.0,sheetLight.w-1.)),1.);
    return;
 }
 if(id>5.5){
    // Cassette stock. The program engraving is in local metric coordinates, not screen space.
    float metalness=mod(floor(id+.5),2.);
    float machine=step(7.5,id);
    float seed=hash21(floor(dim2*311.));
    vec2 rate=mix(vec2(7.71,10.14),vec2(3.14,4.35),machine);
    vec2 g=tex*rate;
    vec2 cell=floor(g);
    float z=hash21(cell+21.*seed);
    float lod=1.-smoothstep(.21,1.3,length(fwidth(g)));
    vec2 cen=abs(fract(g)-.5);
    vec2 cut=smoothstep(vec2(.36,.27),vec2(.43,.36),cen);
    float etch=(1.-cut.x)*(1.-cut.y);
    float groove=1.-lod*(.12*step(.46,cen.y)+.11*step(.48,cen.x));
    float ef=pow(max(0.,1.-abs(dot(n,view))),3.);
    float amount=distance(world,vec3(.0,-5.3,2.1));
    float wavefront=(time-3.71)*13.;
    float pass=exp(-.24*abs(wavefront-amount));
    float glow=mix(.65+.4*cos(time*1.93+u*.16),.64+.32*cos(time*2.+.76*world.z),machine);
    float sweep=mix(pass,exp(-.089*abs(world.z+mod(time,24.)*12.2)),machine);
    float warm1=pow(max(.0,dot(n,normalize(vec3(.35,-.25,.71)))),3.);
    float fresnel=ef*mix(.28,.088,machine)*(.22+.76*lam);
    vec3 sun=vec3(.77,.8,1.)*(.105+.62*lam+.13*cool);
    vec3 fill=vec3(1.,.123,.024)*(.58*warm+.34*warm1);
    vec3 paper=vec3(1.,.90,.73);
    vec3 light=base*(sun+fill);
    float facing=clamp(.23+.56*lam+.56*warm1+.18*cool,0.,1.);
    vec3 substrate=(light*.54+fresnel*vec3(.52,.54,.68)+gloss*.19)*groove;
    substrate+=base*(.18+.47*glow+.50*sweep)*max(.0,lum);
    float led=step(.87,z)*etch*lod;
    vec3 window=mix(ember,paper,step(.962,z));
    substrate+=window*(.1+.46*glow+.44*sweep)*led*(.28+.68*step(.32,lum));
    substrate+=edge*edgeScale*(base*.23+.04*paper);
    vec3 foil=base*(.31+.31*lam+.33*warm1+lum*(.6+.72*facing+.47*sweep));
    foil+=edge*edgeScale*paper*(.05+.1*lum)+.069*gloss;
    color=mix(substrate,foil,metalness);
    if(id>9.5 && id<10.5)color=base*lum;
    if(machine>.5){
        // A grazing source in the spine. Squared falloff between the illuminated slip and the banks.
        float zroom=smoothstep(3.,36.,dist);
        float cue=clamp(metal,.0,1.);
        float explosion=smoothstep(26.,28.,time);
        float tunnel=length(cross(normalize(eye),world))*length(eye)/dist;
        float contact=1.-smoothstep(1.,4.0,abs(world.z));
        float key=.2+.7*max(0.,dot(n,normalize(-world+vec3(.39,.78,1.6))));
        float lamp=exp(-.35*abs(world.z-(eye.z-8.1-.74*cos(time*.53))));
        float cone=smoothstep(.6,1.89,tunnel);
        if(id<9.5){
            float localLamp=exp(-.091*abs(world.z-.72));
            float gain=.094+.742*lamp+.263*localLamp;
            float room=pow(.61+.39*key,2.)*(.066+.327*gain);
            vec3 dusk=base*vec3(.05,.03,.08)*(.18+.45*key);
            color=room*color+dusk+.011*gloss*vec3(.41,.42,.89);
            color+=base*pow(max(0.,(lum-.48)*1.7),3.)*(.053+.87*lamp+.36*localLamp);
            color+=vec3(.0018,.0021,.0041)*(.47+.31*lam);
            color*=mix(.09,1.,smoothstep(.03,.98,veil));
            color*=mix(1.,.17,cue);
            color*=.317+.683*cone;
        }else if(id<11.5){
            color=base*(.14+.36*key+.76*lum+.18*lam)+.05*gloss*base;
            color+=base*edge*edgeScale*.27;
            color*=.25+.69*smoothstep(-10.,.5,world.z);
            color*=.081+.919*cone;
        }else if(id<13.5){
            float phase=atan (world.y,world.x);
            float flash=pow(max(0.,cos(phase-.41*time+world.z*.11)),5.);
            color*=vec3(.881,.73,.78)*(.41+1.14*cue+.57*flash+.42*explosion);
            color*=.035+.965*smoothstep(1.4,5.1,tunnel);
            color*=.298+.702*smoothstep(-20.,-8.,world.z);
        }else{
            color=base*(.52+lum*.62);
            color*=.17+.83*smoothstep(1.09,3.1,tunnel);
        }
    }
    float fadeIn=mix(city,1.,machine);
    float remote=max(.18,1.-smoothstep(.0,270.,dist)*.81);
    color*=fadeIn*mix(1.,remote,machine);
    color*=smoothstep(.02,.98,dist);
    if(id<7.5){
        if(fadeIn<.001)discard;
        float deep=1.-smoothstep(-18.,4.,world.z);
        float farAway=exp(-max(0.,-world.z)*.052);
        float arc=length(world.xy);
        float runner=dot(normalize(world.xy+.001),vec2(cos(.087*world.z+time*.94+4.),sin(.087*world.z+time*.94+4.)));
        float crest=smoothstep(.814,1.,runner);
        float horizon=(.31+.67*farAway);
        float lightBehind=exp(-.064*abs(world.z+3.3*(time-7.)));
        float strip=.155+.32*farAway+.14*pass+.63*crest+.15*lightBehind;
        color*=strip*(.43+.48*horizon);
        if(world.z>1.05)color*=.42+.64*sweep;
        color*=1.-.79*smoothstep(15.85,19.25,time);
        if(lum<.49){
          color*=1.-.61*(1.-abs(dot(n,view)));
          color+=base*.047*smoothstep(.93,1.,runner)*fadeIn;
        }
        color+=base*lightBehind*crest*.2*fadeIn;
        color+=vec3(.009,.012,.021)*deep*fadeIn;
        // Current runs out of the vanishing point, around the outer lip and
        // along the switch. No text texture or flat overlay is used here.
        if(time>11.24){
           float a=100.*fract(id)-.125;
           float sweepAt=11.3+1.34*(1.-clamp((a-6.2)/29.24,0.,1.));
           float age=time-sweepAt;
           float tail=smoothstep(12.17,13.66,time);
           float hero=smoothstep(.59,.66,a)*(1.-smoothstep(6.085,6.104,a));
           if(a>-.03){
              float spark=exp(-16.*abs(age));
              color*=mix(1.,mix(.006,.19+.041*deep,smoothstep(6.14,7.87,a)),tail);
              color+=spark*(.06+.57*lum)*mix(ember,paper,.56*metalness)*fadeIn;
              age=time-(12.6+1.04*clamp((6.13-a)/5.5,0.,1.));
           }else{
              hero=1.-smoothstep(1.96,2.49,abs(world.y-1.03));
              color*=mix(1.,.24+.19*hero,tail);
              age=time-(13.56+.78*clamp((20.2-world.x)/40.4,0.,1.));
           }
           float on=hero*smoothstep(-.10,.049,age);
           float flash=exp(-7.*abs(age));
           vec3 hot=ember*vec3(1.,.30,.22);
           float coat=metalness*clamp(.65*lum+.38*base.g,.0,1.);
           vec3 paperInk=mix(hot,paper,.83*coat+.15*flash);
           float value=.054+.33*base.r+.29*lum+.21*edge+.18*coat;
           color+=fadeIn*on*(value*paperInk+(.51+.43*metalness)*paper*flash+.16*base);
        }
    }
    fog=1.-exp(-dist*mix(.00067,.0091,machine));
 }
 color+=max(base-vec3(.18),vec3(0.))*vec3(.169,.044,.031)*drive*clamp(lum,0.,1.);
 vec3 mist=air+.031*alarm*ember+vec3(.004,.002,.009)*step(7.5,id);
 vec3 finish=mix(color,mist,fog)+.0005;
 if(press.x<.99999 || press.y<.99999)finish*=id>4.5 ? press.x : press.y;
 frag=vec4(finish,1.);
}
//! round
in vec3 p,n;
in vec4 ink;
uniform mat4 vp;
out vec3 pos,nrm;
out vec4 pigment;
void main(){gl_Position=vp*vec4(p,1.);pos=p;nrm=n;pigment=ink;}
//! glass
in vec3 pos,nrm;
uniform vec2 press;
in vec4 pigment;
uniform vec3 eye;
out vec4 frag;
void main(){
 vec3 n=normalize(nrm),v=normalize(eye-pos);
 float l=dot(n,normalize(vec3(-.48,.70,.49)));
 float rim=pow(1.-abs(dot(n,v)),3.);
 float g=pow(max(0.,dot(n,normalize(v+vec3(-.52,.72,.52)))),74.);
 if(pigment.w < -1.99){
    // Folded leaves, modelled with front and return faces in world space.
    float emission=-pigment.w-2.;
    vec3 steel = pigment.rgb * (.093+.37*max(0.,l)+.146*rim+.73*emission);
    steel += vec3(1.,.64,.49)*g*(.018+.041*emission);
    frag=vec4(steel*press.x,1.);
    return;
 }
 vec3 c=pigment.rgb*(.5+.34*l+.44*rim+pigment.w);
 c+=vec3(1.,.81,.55)*g*.95;
 frag=vec4(c,1.);
}
//! point
in vec3 p,color;
in float diam,lum;
out vec3 light;
uniform vec2 res;
uniform mat4 vp;
void main(){
 gl_Position=vp*vec4(p,1.);
 float r=diam*res.y*1.40/max(.01,gl_Position.w);
 gl_PointSize=clamp(r,1.35,150.);
 light=color*lum*min(1.,r*.92);
}
//! spark
in vec3 light;
out vec4 frag;
void main(){
 vec2 u=gl_PointCoord-.5;
 float pp=dot(u,u);
 if(pp>.25)discard;
 frag=vec4(light*(.36*exp(-pp*13.)+1.45*exp(-pp*44.)),0.);
}
//! background
/*utils*/
in vec2 uv;out vec4 frag;
uniform float alarm,time,city,paper,night,inkred;
void main(){
 vec2 p=uv-.5;p.x*=1.78;
 float len=length(p);
 float v=exp(-2.*len*len);
 vec3 c=vec3(.001,.0012,.0026)+v*vec3(.004,.005,.009);
 vec2 q=p-vec2(.14*sin(.44*time),.075);
 c+=vec3(.003,.002,.006)*exp(-7.*dot(q,q));
 c+=alarm*vec3(.186,.014,.006)*exp(-6.*dot(q,q));
 vec3 cream=vec3(.788,.699,.539)*(1.-.14*len);
 c=mix(c,cream,paper);
 c=mix(c,vec3(.731,.019,.005)*(.99-.15*len),inkred);
 c*=1.-night;
 frag=vec4(c,1.);
}
//! typeface
uniform mat4 vp;
uniform vec3 base,t1,t2;
out vec2 uv;
void main(){
   vec2 c[6]=vec2[](vec2(0.,0.),vec2(1.,0.),vec2(1.,1.),vec2(1.,1.),vec2(0.,1.),vec2(0.,0.));
   vec2 v=c[gl_VertexID];
   uv=vec2(v.x,1.-v.y);
   gl_Position=vp*vec4(base+(v.x-.5)*t1+(v.y-.5)*t2,1.);
}
//! print
/*lightwell*/
uniform int tier;
uniform sampler2D stencil;
uniform vec3 inkColor;
uniform float light,opacity,limit,bite;
in vec2 uv;out vec4 frag;
void main(){
   float w=max(.003,fwidth(uv.x)*1.5);
   float coverage=texture(stencil,uv).r;
   if(uv.x<bite-w || uv.x>limit+w || coverage<.005)discard;
   float a=smoothstep(bite-w,bite+w,uv.x)*(1.-smoothstep(limit-w,limit+w,uv.x));
   float gain=tier>0?impression(float(tier)):1.;
  float paper=tier>0?max(0.,sheetLight.w-1.):0.;
  frag=vec4(mix(inkColor*light*gain,vec3(.119,.075,.056),paper),opacity*a*coverage*mix(1.,clamp(gain*1.3,.04,1.),paper));
}
//! blur
uniform sampler2D tex;
uniform vec2 delta;
uniform int first;
in vec2 uv;out vec4 frag;
void main(){
 vec3 rgb=texture(tex,uv).rgb*.227027;
 rgb+=(texture(tex,uv+delta*1.384615).rgb+texture(tex,uv-delta*1.384615).rgb)*.316216;
 rgb+=(texture(tex,uv+delta*3.230769).rgb+texture(tex,uv-delta*3.230769).rgb)*.070270;
 if(first>0)rgb=max(rgb-vec3(.23),0.);
 frag=vec4(rgb,1.);
}
//! develop
uniform sampler2D raw,b0,b1,b2,b3;
uniform float time,alarm,fade,paper,night,inkred,weight,drive;
in vec2 uv;out vec4 frag;
uniform vec4 cursor;
uniform vec2 res;
vec3 hand(vec3 current){
  vec2 p=(vec2(uv.x,1.-uv.y)*vec2(1920.,1080.)-cursor.xy)/max(.01,cursor.z);
  if(cursor.w<.001||p.x< -5.||p.x>56.||p.y< -5.||p.y>72.)return current;
  vec2 v[7]=vec2[](vec2(0.,0.),vec2(4.,54.),vec2(18.,40.),vec2(29.,65.),vec2(40.,59.),vec2(28.,35.),vec2(48.,33.));
  bool inside=false;
  float md=1e6;
  for(int i=0;i<7;i++){
    vec2 a=v[i],b=v[(i+1)%7],ab=b-a;
    md=min(md,length(p-a-ab*clamp(dot(p-a,ab)/dot(ab,ab),0.,1.)));
    if((p.y<a.y)!=(p.y<b.y)){
       if(p.x<(p.y-a.y)*ab.x/ab.y+a.x) inside=!inside;
    }
  }
  float f=inside?-md:md;
  float aa=1220./(res.x*cursor.z);
  vec3 c=mix(vec3(.999,.993,.952),vec3(.034,.036,.047),smoothstep(-1.44-aa,-1.44+aa,f));
  return mix(current,c,(1.-smoothstep(1.47-aa,1.47+aa,f))*cursor.w);
}
void main(){
 vec3 c=texture(raw,uv).rgb;
 c+=(1.+.33*drive)*(.092*texture(b0,uv).rgb+.112*texture(b1,uv).rgb+.108*texture(b2,uv).rgb+.126*texture(b3,uv).rgb);
 c*=1.05-.44*dot(uv-.5,uv-.5);
 c=max(vec3(0.),c-vec3(.0036));
 c.g*=1.-.35*smoothstep(.25,.68,c.r-c.g);
 c=(c*(2.35*c+.145))/(c*(2.20*c+.53)+.198);
 c=pow(max(c,0.),vec3(.49));
 float h=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.005837))+.01*floor(time*27.69)));
 vec3 expNoise=vec3(.014,.016,.022)+(.015+.018*paper)*(h-.5);
 vec3 pressed=c+mix(expNoise,vec3(.002,.002,.003),night);
 pressed=mix(pressed,pressed*vec3(1.,.95,.86),paper*.57);
 frag=vec4(clamp(hand(pressed)*fade,0.,1.)*weight,1.);
}
//! planes
// Native BT.709 limited-range Y'CbCr 4:2:0. Chroma sites are left-centred.
// The RGBA8 target stores four consecutive bytes of a planar frame per texel.
uniform sampler2D frame;
uniform ivec2 size;
out vec4 bytes;
float luma(int x, int y){
    return (16.+219.*dot(texelFetch(frame,ivec2(x,y),0).rgb,vec3(.2126,.7152,.0722)))/255.;
}
float chroma(int x,int y,vec3 weights){
    vec2 wh=vec2(size);
    vec2 position=vec2(float(x*2),float(size.y-y*2-1));
    vec3 c=(textureLod(frame,position/wh,0.).rgb+textureLod(frame,(position+vec2(1.,0.))/wh,0.).rgb)*.5;
    return (128.+224.*dot(c,weights))/255.;
}
void main(){
    int x=int(gl_FragCoord.x)*4;
    int y=int(gl_FragCoord.y);
    if(y<size.y){
        y=size.y-y-1;
        bytes=vec4(luma(x,y),luma(x+1,y),luma(x+2,y),luma(x+3,y));
    }else{
        bool isV=y>=size.y+size.y/4;
        y=(y-size.y-(isV?size.y/4:0))*2;
        if(x>=size.x/2){x-=size.x/2;y++;}
        vec3 m=isV?vec3(.5,-.4541529083,-.0458470917):vec3(-.114572106,-.385427894,.5);
        bytes=vec4(chroma(x,y,m),chroma(x+1,y,m),chroma(x+2,y,m),chroma(x+3,y,m));
    }
}
