import tempfile
import unittest
from pathlib import Path
import zipfile

from ork_importer import load_ork


class OpenRocketImportTests(unittest.TestCase):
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
