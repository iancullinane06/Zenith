import math
import tempfile
import unittest
from pathlib import Path
import zipfile

from zenith.ork_importer import load_ork, set_component_color


class OpenRocketImportTests(unittest.TestCase):
    def test_ogive_nose_has_specified_base_radius(self):
        for radius, length in ((0.048, 0.504), (0.076, 0.75)):
            with self.subTest(radius=radius, length=length), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "nose.ork"
                path.write_text(
                    f"""<openrocket><rocket><subcomponents><stage><subcomponents>
                    <nosecone><length>{length}</length><shape>ogive</shape>
                      <aftradius>{radius}</aftradius>
                    </nosecone></subcomponents></stage></subcomponents></rocket></openrocket>""",
                    encoding="utf-8",
                )
                mesh = load_ork(path).GetMapper().GetInput()
                base = [
                    math.hypot(point[0], point[1])
                    for i in range(mesh.GetNumberOfPoints())
                    for point in [mesh.GetPoint(i)]
                    if abs(point[2]) < 1e-6
                ]
                self.assertTrue(base)
                self.assertAlmostEqual(max(base), radius, places=6)
                self.assertAlmostEqual(min(base), radius, places=6)

    def test_component_colors_survive_reduction_and_can_be_changed_individually(self):
        xml = """<openrocket><rocket><subcomponents><stage><subcomponents>
          <nosecone><name>Nose</name><length>0.1</length><aftradius>0.02</aftradius></nosecone>
          <bodytube><name>Body</name><length>0.3</length><radius>0.02</radius><thickness>0.001</thickness>
            <subcomponents><trapezoidfinset><name>Fins</name><fincount>3</fincount>
              <thickness>0.003</thickness><rootchord>0.1</rootchord><tipchord>0.05</tipchord>
              <sweeplength>0.03</sweeplength><height>0.05</height>
            </trapezoidfinset></subcomponents>
          </bodytube>
        </subcomponents></stage></subcomponents></rocket></openrocket>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rocket.ork"
            path.write_text(xml, encoding="utf-8")
            for reduction in (0, 0.5):
                with self.subTest(reduction=reduction):
                    actor = load_ork(path, reduction)
                    mesh = actor.GetMapper().GetInput()
                    colors = mesh.GetCellData().GetScalars()
                    components = actor.zenith_components
                    self.assertEqual([c.name for c in components], ["Nose", "Body", "Fins"])
                    self.assertEqual([c.color for c in components],
                                     [(70, 145, 235), (150, 150, 155), (155, 95, 220)])
                    self.assertEqual(colors.GetNumberOfTuples(), mesh.GetNumberOfCells())
                    self.assertEqual(sum(c.count for c in components), mesh.GetNumberOfCells())
                    for component in components:
                        for cell in range(component.start, component.start + component.count):
                            self.assertEqual(colors.GetTuple3(cell), component.color)
                    set_component_color(actor, components[1], (10, 20, 30))
                    self.assertEqual(colors.GetTuple3(components[1].start), (10, 20, 30))
                    self.assertEqual(colors.GetTuple3(components[0].start), (70, 145, 235))
                    self.assertEqual(colors.GetTuple3(components[2].start), (155, 95, 220))

    def _load_fin(self, fin_xml):
        xml = f"""<openrocket><rocket><subcomponents><stage><subcomponents>
          <bodytube><length>0.4</length><radius>0.05</radius><thickness>0.002</thickness>
            <subcomponents>{fin_xml}</subcomponents>
          </bodytube>
        </subcomponents></stage></subcomponents></rocket></openrocket>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fins.ork"
            path.write_text(xml, encoding="utf-8")
            return load_ork(path).GetMapper().GetInput()

    def test_imports_supported_components_with_nested_positions(self):
        xml = """<?xml version="1.0"?>
<openrocket>
  <rocket><subcomponents><stage><subcomponents>
    <nosecone><name>Nose</name><length>0.1</length><shape>conical</shape>
      <aftradius>0.02</aftradius><axialoffset method="top">0.1</axialoffset>
    </nosecone>
    <bodytube><name>Body</name><length>0.3</length><radius>0.02</radius>
      <thickness>0.001</thickness><axialoffset method="top">0.1</axialoffset>
      <subcomponents>
        <innertube><name>Motor tube</name><length>0.2</length><outerradius>0.006</outerradius>
          <thickness>0.001</thickness><axialoffset method="bottom">0</axialoffset>
        </innertube>
        <centeringring><name>Ring</name><length>0.005</length><outerradius>auto</outerradius>
          <innerradius>auto</innerradius><axialoffset method="bottom">-0.05</axialoffset>
        </centeringring>
        <bulkhead><name>Bulkhead</name><length>0.004</length><outerradius>auto</outerradius>
          <axialoffset method="top">0.02</axialoffset>
        </bulkhead>
      </subcomponents>
    </bodytube>
  </subcomponents></stage></subcomponents></rocket>
</openrocket>
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rocket.ork"
            path.write_text(xml, encoding="utf-8")
            actor = load_ork(path)

        mesh = actor.GetMapper().GetInput()
        bounds = mesh.GetBounds()
        self.assertGreater(mesh.GetNumberOfCells(), 0)
        self.assertAlmostEqual(bounds[4], 0.0, places=5)
        self.assertAlmostEqual(bounds[5], 0.4, places=5)
        self.assertAlmostEqual(bounds[1], 0.02, places=5)

    def test_rejects_files_without_supported_components(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.ork"
            path.write_text("<openrocket><rocket><subcomponents /></rocket></openrocket>",
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "none of the supported components"):
                load_ork(path)

    def test_imports_xml_document_inside_ork_archive(self):
        xml = """<openrocket><rocket><subcomponents><stage><subcomponents>
          <bodytube><length>0.2</length><radius>0.01</radius><thickness>0.001</thickness>
          </bodytube>
        </subcomponents></stage></subcomponents></rocket></openrocket>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rocket.ork"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("rocket.ork", xml)
            actor = load_ork(path)

        self.assertGreater(actor.GetMapper().GetInput().GetNumberOfCells(), 0)

    def test_imports_multiple_centering_rings(self):
        xml = """<openrocket><rocket><subcomponents><stage><subcomponents>
          <centeringring><name>Ring</name><length>0.005</length><outerradius>0.01</outerradius>
            <innerradius>0.005</innerradius><instancecount>2</instancecount>
            <instanceseparation>0.02</instanceseparation>
          </centeringring>
        </subcomponents></stage></subcomponents></rocket></openrocket>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rings.ork"
            path.write_text(xml, encoding="utf-8")
            mesh = load_ork(path).GetMapper().GetInput()

        self.assertAlmostEqual(mesh.GetBounds()[5], 0.025, places=5)

    def test_positions_serial_components_across_stages(self):
        xml = """<openrocket><rocket><subcomponents>
          <stage><subcomponents>
            <nosecone><name>Nose</name><length>0.1</length><aftradius>0.02</aftradius></nosecone>
            <bodytube><name>Upper</name><length>0.3</length><radius>0.02</radius><thickness>0.001</thickness></bodytube>
            <bodytube><name>Lower</name><length>0.2</length><radius>0.02</radius><thickness>0.001</thickness></bodytube>
          </subcomponents></stage>
          <stage><subcomponents>
            <transition><name>Booster transition</name><length>0.1</length><thickness>0.002</thickness><foreradius>0.02</foreradius><aftradius>0.025</aftradius></transition>
            <bodytube><name>Booster</name><length>0.4</length><radius>0.025</radius><thickness>0.001</thickness></bodytube>
          </subcomponents></stage>
        </subcomponents></rocket></openrocket>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stages.ork"
            path.write_text(xml, encoding="utf-8")
            actor = load_ork(path)

        mesh = actor.GetMapper().GetInput()
        bounds = mesh.GetBounds()
        self.assertAlmostEqual(bounds[4], -0.1, places=5)
        self.assertAlmostEqual(bounds[5], 1.0, places=5)
        self.assertIn(("Booster transition", "transition"),
                      [(component.name, component.tag) for component in actor.zenith_components])

    def test_imports_cerbie_openrocket_design(self):
        path = Path(__file__).resolve().parents[1] / "assets" / "Cerbie.ork"
        actor = load_ork(path)

        mesh = actor.GetMapper().GetInput()
        self.assertGreater(mesh.GetNumberOfCells(), 0)
        self.assertGreater(mesh.GetBounds()[5], 2.5)

    def test_imports_rotated_trapezoidal_fin_set(self):
        mesh = self._load_fin("""<trapezoidfinset><name>Fins</name>
          <fincount>4</fincount><rotation>0</rotation><thickness>0.003</thickness>
          <rootchord>0.1</rootchord><tipchord>0.05</tipchord>
          <sweeplength>0.07</sweeplength><height>0.1</height>
          <radiusoffset method="surface">0</radiusoffset>
          <axialoffset method="bottom">0</axialoffset>
        </trapezoidfinset>""")
        bounds = mesh.GetBounds()

        self.assertGreater(mesh.GetNumberOfCells(), 0)
        self.assertAlmostEqual(bounds[0], -0.15, places=5)
        self.assertAlmostEqual(bounds[1], 0.15, places=5)
        self.assertAlmostEqual(bounds[5], 0.42, places=5)

    def test_imports_elliptical_fin_set(self):
        mesh = self._load_fin("""<ellipticalfinset><name>Elliptical fins</name>
          <fincount>1</fincount><rotation>0</rotation><thickness>0.003</thickness>
          <rootchord>0.1</rootchord><height>0.08</height>
          <radiusoffset method="surface">0</radiusoffset>
          <position type="bottom">0</position>
        </ellipticalfinset>""")
        bounds = mesh.GetBounds()

        self.assertGreater(mesh.GetNumberOfCells(), 0)
        self.assertAlmostEqual(bounds[1], 0.13, places=5)
        self.assertAlmostEqual(bounds[5], 0.4, places=5)

    def test_imports_freeform_fin_set(self):
        mesh = self._load_fin("""<freeformfinset><name>Freeform fins</name>
          <fincount>1</fincount><rotation>0</rotation><thickness>0.003</thickness>
          <radiusoffset method="surface">0</radiusoffset>
          <position type="bottom">0</position>
          <finpoints>
            <point x="0" y="0"/><point x="0.04" y="0.06"/>
            <point x="0.11" y="0.055"/><point x="0.08" y="0"/>
          </finpoints>
        </freeformfinset>""")
        bounds = mesh.GetBounds()

        self.assertGreater(mesh.GetNumberOfCells(), 0)
        self.assertAlmostEqual(bounds[1], 0.11, places=5)
        self.assertAlmostEqual(bounds[5], 0.43, places=5)


if __name__ == "__main__":
    unittest.main()
