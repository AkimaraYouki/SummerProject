"""Keep the supplied CAD intact and make a mass-corrected play variant.

Matches the project's existing 2894 g total-mass correction: add the residual
to trunk at its CAD CoM and scale that link's inertia. This is an assumption,
not an identified distribution of wiring/fasteners or a measured CoM.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]


def prepare(source, dest, total_kg=2.894):
    tree = ET.parse(source)
    root = tree.getroot()
    cad_mass = sum(float(m.get('value')) for m in root.findall('.//mass'))
    inertial = root.find("link[@name='trunk_assembly']/inertial")
    m = inertial.find('mass')
    before = float(m.get('value'))
    after = before + total_kg - cad_mass
    if after <= 0:
        raise ValueError('Invalid corrected trunk mass')
    m.set('value', f'{after:.12g}')
    for key, value in inertial.find('inertia').attrib.items():
        inertial.find('inertia').set(key, f'{float(value)*after/before:.12g}')
    data = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    if not dest.exists() or dest.read_bytes() != data:
        dest.write_bytes(data)
    meta = dict(source=source.name, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                cad_mass_kg=cad_mass, total_mass_kg=total_kg,
                added_trunk_mass_kg=total_kg-cad_mass,
                assumption='all residual mass at CAD trunk CoM; inertia scaled by trunk mass ratio',
                measured_mass_source='existing 2026-09-16 project record; not reweighed today')
    dest.with_suffix('.mass.json').write_text(json.dumps(meta, indent=2)+'\n')
    return meta


if __name__ == '__main__':
    print(json.dumps(prepare(ROOT/'robot_color/robot.urdf', ROOT/'robot_color/robot_m2894.urdf'), indent=2))
