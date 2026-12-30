"""Rebuild the twin from the saved native REV 7 master. Run at repository root."""
from pathlib import Path
import subprocess, sys

base=Path('experiments/runs/uav_rev7')
out=Path('models/rev8')
out.mkdir(parents=True,exist_ok=True)
exe=base/'tools/OpenVSP-3.57.1-win64/vspscript.exe'
def run(name,script):
    f=out/(name+'.vspscript')
    f.write_text(script)
    with (out/(name+'.log')).open('w') as log:
        subprocess.run([exe,'-script',f],stdout=log,stderr=subprocess.STDOUT,check=True)

code=f'''void main(){{
ReadVSPFile("{base.as_posix()}/UAV_REV_7_ailerons.vsp3");
string f=FindGeomsWithName("REV7 fuselage CAD sections")[0];
SetGeomName(f,"REV8 tapered fuselage");
string settings=FindContainer("VSPAEROSettings",0);
SetParmVal(settings,"Xcg","VSPAEROSettings",.303);
string wing=FindGeomsWithName("Clark Y main wing - 2 deg incidence")[0];
string ss=GetSubSurf(wing,0);
SetParmVal(settings,"Surf_"+ss+"_1_Gain","ControlSurfaceGroup_2",1);
DeleteGeom(FindGeomsWithName("10x4.5R pusher - approximate blades")[0]);
DeleteGeom(FindGeomsWithName("A2212 920 KV motor exterior envelope")[0]);
string fs=GetXSecSurf(f,0);
SetParmVal(f,"XLocPercent","XSec_10",.94);
SetParmVal(f,"XLocPercent","XSec_11",.985);
SetXSecWidthHeight(GetXSec(fs,10),.029,.025);
SetXSecWidthHeight(GetXSec(fs,11),.007,.006);
Update();
'''
for i,(side,y) in enumerate([('port',-.35),('starboard',.35)]):
    code+=f'''
string p{i}=AddGeom("PROP"); SetGeomName(p{i},"{side} tractor 1045");
SetParmVal(p{i},"Diameter","Design",.254);
SetParmVal(p{i},"NumBlade","Design",2);
SetParmVal(p{i},"Beta34","Design",10.82);
SetParmVal(p{i},"ReverseFlag","Design",{i});
SetParmVal(p{i},"X_Rel_Location","XForm",.196014);
SetParmVal(p{i},"Y_Rel_Location","XForm",{y});
SetParmVal(p{i},"Z_Rel_Location","XForm",-.022);
'''
    for label,x,length,diam,stations in [('motor',.201,.031,.028,[.04,.5,.96]),('nacelle',.23,.209,.046,[.04,.28,.72])]:
        n=label+str(i)
        code+=f'''
string {n}=AddGeom("FUSELAGE"); SetGeomName({n},"{side} {label}");
SetParmVal({n},"Length","Design",{length});
SetParmVal({n},"X_Rel_Location","XForm",{x});
SetParmVal({n},"Y_Rel_Location","XForm",{y});
SetParmVal({n},"Z_Rel_Location","XForm",-.022);
SetParmVal({n},"OrderPolicy","Design",FUSE_FREE);
'''
        for j,u in enumerate(stations,1):
            d=diam*([.75,1,.65][j-1] if label=='nacelle' else 1)
            code+=f'SetParmVal({n},"XLocPercent","XSec_{j}",{u});SetXSecWidthHeight(GetXSec(GetXSecSurf({n},0),{j}),{d},{d});\n'
code+='''
Update();
WriteVSPFile("models/rev8/REV8.vsp3",SET_ALL);
ExportFile("models/rev8/REV8.stl",SET_ALL,EXPORT_STL);
while(GetNumTotalErrors()>0){ErrorObj e=PopLastError();Print(e.GetErrorString());}
}'''
if ('--aero' in sys.argv or '--corrected' in sys.argv) and '--allow-vsploads' not in sys.argv:
    raise SystemExit('OpenVSP 3.57.1 vsploads crashed on this host. Use the archived polars or explicitly opt into the sweep with --allow-vsploads.')
run('twin',code)
if '--aero' in sys.argv or '--corrected' in sys.argv:
    template=(base/'flight_neutral.vspscript').read_text().replace('experiments/runs/uav_rev7/','models/rev8/').replace('UAV_REV_7_ailerons','REV8')
    for case,r,l,a in [('clean',0,0,0),('roll',0,0,10),('yaw',10,10,0),('pitch',10,-10,0),('mixed',15,-5,10),('full',0,0,0)]:
        if '--corrected' in sys.argv and case not in ('roll','mixed'):
            continue
        script=template.replace('flight_neutral',case).replace('Group_0", 0',f'Group_0", {r}').replace('Group_1", 0);',f'Group_1", {l});\nSetParmVal(settings,"DeflectionAngle","ControlSurfaceGroup_2",{a});')
        if case=='full':
            script=script.replace('bodySet = {-1}','bodySet = {5}')
        run(case,script)
