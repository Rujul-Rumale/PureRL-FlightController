"""Generate the provisional REV 7 JSBSim models from documented assumptions."""
from pathlib import Path
import json
import math

from src.sim.propulsion import EstimatedPropulsionMap

ROOT = Path(__file__).resolve().parents[1]


def value(x):
    return f"<value>{x}</value>"


def prop(name):
    return f"<property>{name}</property>"


def product(*terms):
    return "<product>" + "".join(terms) + "</product>"


def total(*terms):
    return "<sum>" + "".join(terms) + "</sum>"


def function(name, expression):
    return f'<function name="{name}">{expression}</function>'


def table(variable, points):
    rows = "\n".join(f"{x} {y}" for x, y in points)
    return f'<table><independentVar lookup="row">{variable}</independentVar><tableData>{rows}</tableData></table>'


def build(battery, mass=None):
    name = 'uav_rev7_' + battery.lower()
    motor = EstimatedPropulsionMap(ROOT/'configs/aircraft/uav_rev7_propulsion.json', battery)
    speeds = list(range(0, 31)) + [40, 60, 100]
    throttles = [i/20 for i in range(21)]
    rows = [' '.join(str(u) for u in throttles)]
    for speed in speeds:
        forces = [motor.estimate(u, speed).thrust_n/4.4482216152605 for u in throttles]
        rows.append(f'{speed/.3048:.8f} ' + ' '.join(f'{force:.9f}' for force in forces))
    thrust_table = ('<table><independentVar lookup="row">velocities/vt-fps</independentVar>'
                    '<independentVar lookup="column">fcs/throttle-cmd-norm</independentVar>'
                    '<tableData>' + '\n'.join(rows) + '</tableData></table>')
    channels = []
    for channel, trim in [('aileron','roll'),('elevator','pitch'),('rudder','yaw')]:
        channels.append(f'''<summer name="fcs/{channel}-total"><input>fcs/{channel}-cmd-norm</input>
        <input>fcs/{trim}-trim-cmd-norm</input><clipto><min>-1</min><max>1</max></clipto></summer>''')
    channels.extend([
        '<summer name="fcs/tail-right"><input>fcs/elevator-total</input><input>fcs/rudder-total</input><clipto><min>-1</min><max>1</max></clipto></summer>',
        '<summer name="fcs/tail-left"><input>fcs/elevator-total</input><input>-fcs/rudder-total</input><clipto><min>-1</min><max>1</max></clipto></summer>',
    ])
    for axis, expr in [('de',product(value(math.radians(25)/2),total(prop('fcs/tail-right'),prop('fcs/tail-left')))),
                       ('dr',product(value(math.radians(25)/2),total(prop('fcs/tail-right'),product(value(-1),prop('fcs/tail-left')))))]:
        channels.append(f'<fcs_function name="fcs/{axis}"><function>{expr}</function></fcs_function>')
    density_scale = '<quotient><property>atmosphere/rho-slugs_ft3</property><value>0.0023768924</value></quotient>'
    channels.append(f'<fcs_function name="fcs/thrust-lbs"><function>{product(thrust_table,density_scale)}</function></fcs_function>')
    # The full-angle extension and damping coefficients are explicit surrogate assumptions.
    cl_table = table('aero/alpha-rad',[(math.radians(a),cl) for a,cl in
                    [(-180,0),(-90,0),(-20,-.6),(-12,-.6),(-6,-.077),(0,.462),(4,.821),(8,1.05),(12,.9),(20,.65),(90,0),(180,0)]])
    cl = total(cl_table, product(value(.20),prop('fcs/de')))
    cd = total(value(.037),product(value(.03),prop('aero/cl'),prop('aero/cl')),
               product(value(.06),prop('fcs/de'),prop('fcs/de')),
               product(value(1.2),'<pow><sin><property>aero/alpha-rad</property></sin><value>2</value></pow>'))
    qbar_s = [prop('aero/qbar-psf'),prop('metrics/Sw-sqft')]
    aero = function('aero/cl',cl)
    expressions = {
        'LIFT': ([], prop('aero/cl')),
        'DRAG': ([], cd),
        'SIDE': ([], total(product(value(-.3),prop('aero/beta-rad')),product(value(.12),prop('fcs/dr')))),
        'ROLL': ([prop('metrics/bw-ft')], total(product(value(-.03),prop('aero/beta-rad')),
            product(value(-.5),prop('aero/bi2vel'),prop('velocities/p-aero-rad_sec')),
            product(value(.042),prop('fcs/aileron-total')))),
        'PITCH': ([prop('metrics/cbarw-ft')], total(value(-.091914),
            product(value(-.413),prop('aero/alpha-rad')),product(value(-.36),prop('fcs/de')),
            product(value(-5),prop('aero/ci2vel'),prop('velocities/q-aero-rad_sec')))),
        'YAW': ([prop('metrics/bw-ft')], total(product(value(.07),prop('aero/beta-rad')),
            product(value(-.08),prop('aero/bi2vel'),prop('velocities/r-aero-rad_sec')),
            product(value(-.08),prop('fcs/dr')))),
    }
    for axis,(length,expr) in expressions.items():
        aero += f'<axis name="{axis}">' + function('aero/'+axis.lower(),product(*qbar_s,*length,expr)) + '</axis>'
    xml = f'''<?xml version="1.0"?>
<fdm_config name="{name}" version="2.0" release="ALPHA">
<fileheader><author>REV 7 simulation project</author><description>Provisional engineering surrogate. See docs/UAV_REV7_SIMULATION.md.</description></fileheader>
<metrics><wingarea unit="M2">.478258</wingarea><wingspan unit="M">2.286003</wingspan><chord unit="M">.209211446</chord>
<location name="AERORP" unit="M"><x>.307365811</x><y>0</y><z>.005</z></location></metrics>
<mass_balance><ixx unit="KG*M2">.28</ixx><iyy unit="KG*M2">.07</iyy><izz unit="KG*M2">.34</izz>
<emptywt unit="LBS">{2.2/.45359237}</emptywt><location name="CG" unit="M"><x>.307365811</x><y>0</y><z>.005</z></location></mass_balance>
<ground_reactions/>
<external_reactions><force name="motor" frame="BODY"><location unit="M"><x>.8965</x><y>0</y><z>.027</z></location>
<direction><x>1</x><y>0</y><z>0</z></direction><function><property>fcs/thrust-lbs</property></function></force></external_reactions>
<flight_control name="REV7 mixed tail"><property value="0">fcs/throttle-cmd-norm</property><channel name="controls">{''.join(channels)}</channel></flight_control>
<aerodynamics>{aero}</aerodynamics>
</fdm_config>'''
    if mass is not None:
        import xml.etree.ElementTree as ET
        name = f"rev8_{round(mass*10)}"
        root = ET.fromstring(xml.replace("REV7","REV8").replace("REV 7","REV 8")
            .replace("UAV_REV7_SIMULATION","REV8").replace("<value>0.037</value>","<value>0.041</value>"))
        # Map small-deflection slopes from the thin-surface sweep to the existing
        # positive-roll / negative-rudder-yaw JSBSim command convention.
        for axis, control, coefficient in [('roll','fcs/aileron-total',.0375),('yaw','fcs/dr',-.0221)]:
            for term in root.find(f".//function[@name='aero/{axis}']").iter('product'):
                if term.findtext('property')==control:
                    term.find('value').text=str(coefficient)
        for axis,control,gain in [('yaw','fcs/aileron-total',-.00205),('roll','fcs/dr',.0118)]:
            root.find(f".//function[@name='aero/{axis}']/product/sum").append(ET.fromstring(product(value(gain),prop(control))))
        root.set("name", name)
        balance = root.find("mass_balance")
        balance.find("location/x").text=".303"
        # REV 8 full model 0/2/4 degree neutral polars at the original moment reference.
        pitch = root.find(".//function[@name='aero/pitch']/product/sum")
        pitch.find("value").text="-.08314364"
        pitch.find("product/value").text="-.305"
        lift = root.find(".//function[@name='aero/cl']//tableData")
        lift.text="\n".join(x.split()[0]+" "+str({0:.439766,4:.804431}.get(round(math.degrees(float(x.split()[0]))),x.split()[1])) for x in lift.text.splitlines() if x.strip())
        balance.find("emptywt").text = str(mass/.45359237)
        # Two 90 g installations replace 70 g aft. Remainder scaled about the chosen CG.
        for key,old,arm,offset in [('ixx',.28,0,.35**2),('iyy',.07,.59**2,.077**2),
                                   ('izz',.34,.59**2,.35**2+.077**2)]:
            balance.find(key).text = str((old-.07*arm)*(mass-.18)/2.13+.18*offset)
        reactions = root.find("external_reactions")
        motor_xml = ET.tostring(reactions[0],encoding="unicode")
        reactions.clear()
        controls = root.find("flight_control")
        channel = controls.find("channel")
        channel.remove(channel[-1])
        for side,y in [('left',-.35),('right',.35)]:
            for key,default in [('input',0),('health',1)]:
                controls.insert(0,ET.fromstring(f'<property value="{default}">fcs/{side}-{key}</property>'))
            expr = product(thrust_table.replace("throttle-cmd-norm",side+"-input"),density_scale,prop("fcs/"+side+"-health"))
            channel.append(ET.fromstring(f'<fcs_function name="fcs/{side}-lbs"><function>{expr}</function></fcs_function>'))
            force = ET.fromstring(motor_xml.replace('thrust-lbs',side+'-lbs'))
            force.set('name',side)
            for axis,v in zip('xyz',[.196014,y,-.022]):
                force.find("location/"+axis).text=str(v)
            reactions.append(force)
        channel.append(ET.fromstring('<summer name="fcs/thrust-lbs"><input>fcs/left-lbs</input><input>fcs/right-lbs</input></summer>'))
        ET.indent(root)
        xml = ET.tostring(root,encoding='unicode')
    folder = ROOT/'models/aircraft'/name
    folder.mkdir(parents=True,exist_ok=True)
    (folder/(name+'.xml')).write_text(xml)
    cfg=json.loads((ROOT/'configs/aircraft/c172p.json').read_text())
    cfg.update(aircraft_id=name,aircraft_path='../../models/aircraft',source='Provisional REV 7 surrogate',
               scale_disclaimer='Estimated UAV dynamics and propulsion. Parameters require validation.')
    cfg['nominal_trim'].update(h_sl_ft=100/.3048,vc_kts=11/.5144444444)
    cfg['jsbsim_properties']['thrust']='fcs/thrust-lbs'
    cfg['external_propulsion_trim']=True
    cfg['trim_initial_throttle']=.9 if battery=='3S' else .65
    cfg['envelope_limits'].update(min_tas_mps=8.,max_tas_mps=25.,max_pitch_rad=.7)
    if mass is not None:
        cfg=json.loads((ROOT/'configs/aircraft/uav_rev7_2kg_3s_v2.json').read_text())
        cfg.update(aircraft_id=name,source="REV8 3S twin estimate",twin=True,trim_initial_throttle=.68,
                   policy_schema="rev8-40x5-v1",scale_disclaimer="Provisional REV8 simulation limits and inertias")
        cfg['nominal_trim']['vc_kts']=11/.5144444444444445
        cfg['observation_scales']['nominal_ias_mps']=11
    cfg.pop('ground_ic',None)
    (ROOT/'configs/aircraft'/(name+'.json')).write_text(json.dumps(cfg,indent=2)+'\n')


if __name__ == '__main__':
    for battery in ('3S','4S'):
        build(battery)
