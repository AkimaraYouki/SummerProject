"""URDF 원본 색을 USD 시각 메시의 displayColor와 RTX 재질로 보존한다.

반복 부품은 importer가 이름을 바꾸므로 /meshes 참조를 먼저 확인한다.
콜라이더·질량·관절은 수정하지 않는다. 인스턴스의 원본 /visuals에 바인딩한다.
    ~/.odm-tools/bin/python scripts/setup/inject_materials.py --all-assets
"""

import argparse
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def inject(stage, colors, dry_run=False):
    """Color the non-instance /visuals library; instances inherit bindings.

    Never edit collider meshes or articulation/physics attributes. A bound
    preview surface also works in RTX, where displayColor alone may look white.
    """
    hit, missing = 0, set()
    for prim in list(stage.TraverseAll()):
        if not prim.IsA(UsdGeom.Mesh) or not str(prim.GetPath()).startswith('/visuals/'):
            continue
        key = None
        p = prim.GetParent()
        while p and p.GetPath().pathString != '/':
            refs = p.GetMetadata('references')
            # Importer renames repeated instances part_17, part_18, ...;
            # their /meshes/<actual STL stem> reference is authoritative.
            candidates = [r.primPath.name for r in refs.GetAppliedItems()
                          if str(r.primPath).startswith('/meshes/')] if refs else []
            candidates += [p.GetName(), re.sub(r'_\d+$', '', p.GetName())]
            for cand in candidates:
                if cand in colors:
                    key = cand
                    break
            if key:
                break
            p = p.GetParent()
        if key is None:
            missing.add(str(prim.GetPath()))
            continue
        hit += 1
        if dry_run:
            continue
        rgb = tuple(colors[key][:3])
        mesh = UsdGeom.Mesh(prim)
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))
        ident = hashlib.sha256(repr(rgb).encode()).hexdigest()[:12]
        # Keep the material inside the referenced visual subtree. A /Looks
        # sibling of the articulation root disappears when Isaac references
        # only the default prim, leaving RTX with unbound white meshes.
        mat = UsdShade.Material.Define(stage, prim.GetPath().AppendChild('CAD_' + ident))
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('Surface'))
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.55)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    return hit, sorted(missing)


def urdf_colors(urdf):
    """STL 파일 stem -> (r, g, b). 같은 메시가 여러 번 쓰이면 첫 색을 쓴다."""
    out = {}
    for vis in ET.parse(urdf).getroot().iter("visual"):
        mesh = vis.find("geometry/mesh")
        color = vis.find("material/color")
        if mesh is None or color is None:
            continue
        stem = os.path.splitext(os.path.basename(mesh.get("filename", "")))[0]
        rgba = [float(x) for x in color.get("rgba", "").split()]
        if stem and len(rgba) >= 3:
            out.setdefault(stem, tuple(rgba[:3]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", default=os.path.join(ROOT, "robot", "robot.urdf"))
    ap.add_argument("--usd", nargs="*", default=[
        os.path.join(ROOT, "robot", "usd", "configuration", "open_duck_mini_v2_base.usd"),
        os.path.join(ROOT, "robot", "usd", "configuration", "open_duck_mini_v2_physics.usd"),
    ], help="메시는 최상위가 아니라 configuration/ 레이어에 있다")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument('--color-urdf', default=os.path.join(ROOT, 'robot_color', 'robot.urdf'))
    ap.add_argument('--all-assets', action='store_true', help='기본·큰 발·2894 g 자산의 base 레이어')
    ap.add_argument('--if-needed', action='store_true', help='색상 소스와 USD가 같으면 생략')
    a = ap.parse_args()

    colors = urdf_colors(a.urdf)
    if os.path.isfile(a.color_urdf):
        colors.update(urdf_colors(a.color_urdf))
    print(f"[info] URDF 색 {len(colors)}종")

    if a.all_assets:
        a.usd = [os.path.join(ROOT, rel) for rel in (
            'robot/usd/configuration/open_duck_mini_v2_base.usd',
            'big_foot/usd/configuration/open_duck_mini_v2_bigfoot_base.usd',
            'big_foot/usd/configuration/open_duck_mini_v2_bigfoot_m2894_base.usd')]

    for usd in a.usd:
        if not os.path.isfile(usd):
            print('[skip] 생성되지 않은 USD:', usd)
            continue
        stamp = usd + '.appearance.json'
        source = hashlib.sha256(json.dumps(colors, sort_keys=True).encode() + open(__file__, 'rb').read()).hexdigest()
        signature = dict(source=source, size=os.stat(usd).st_size, mtime_ns=os.stat(usd).st_mtime_ns)
        if a.if_needed and os.path.isfile(stamp) and json.load(open(stamp)) == signature:
            print('[ok] 색상 최신:', os.path.basename(usd))
            continue
        stage = Usd.Stage.Open(usd, Usd.Stage.LoadAll)
        hit, missing = inject(stage, colors, a.dry_run)
        name = os.path.basename(usd)
        print(f"[info] {name}: 색 입힘 {hit} · 못 찾음 {len(missing)}")
        for path in missing:
            print('[unmatched]', path)
        if not a.dry_run:
            stage.GetRootLayer().Save()
            signature.update(size=os.stat(usd).st_size, mtime_ns=os.stat(usd).st_mtime_ns)
            with open(stamp, 'w') as f:
                json.dump(signature, f)
            print(f"[ok] 저장: {name}")
    if a.dry_run:
        print("[dry-run] 저장하지 않음")


if __name__ == "__main__":
    main()
