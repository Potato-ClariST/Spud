"""Build-time contracts must reject semantically incompatible but ABI-compatible kernels."""
from copy import deepcopy
import unittest

from stage_shared import HERE, catalog, load


class TestCatalog(unittest.TestCase):
    def test_all_recorded_recipes(self):
        for path in sorted((HERE/"recipes").glob("*.json")):
            with self.subTest(path=path.name):
                recipe=load(path)
                images,signatures,generated=catalog(recipe)
                self.assertEqual(set(images),set(recipe["images"]))
                self.assertEqual(len(signatures),len(recipe["rules"]))
                for row in recipe["rules"]:
                    self.assertEqual(generated.count('symbol:c"'+row["symbol"]+'"'),1)

    def test_wrong_geometry(self):
        original=load(HERE/"recipes/s3.json")
        for index,changes in [
            (0,dict(threads=128)),(0,dict(op="Iq3S")),(0,dict(symbol="iqd_stream_12")),
            (0,dict(symbol="unmeasured")), (1,dict(shapes=[[4096,6657]])),
            (2,dict(range=[128,512])),(3,dict(tile=[64,1024])),
            (3,dict(shapes=[[1025,64]])), (3,dict(shapes=[[1024,0]])),
            (4,dict(shapes=[[3072,0]])), (5,dict(shapes=[[128,1]])),
            (6,dict(image="absent")), (7,dict(threads=64)), (8,dict(range=[10,128])),
            (8,dict(tile=[16,128])), (8,dict(group="q8")),
        ]:
            with self.subTest(index=index,changes=changes):
                r=deepcopy(original)
                r["rules"][index].update(changes)
                with self.assertRaises(ValueError):
                    catalog(r)

    def test_repeated_symbol(self):
        recipe=load(HERE/"recipes/s3.json")
        recipe["rules"].append(deepcopy(recipe["rules"][0]))
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            catalog(recipe)

    def test_split_contract(self):
        original=load(HERE/"recipes/s4.json")
        for changes in [dict(range=[1,64]),dict(range=[17,65]),dict(shapes=[[256,2]]),
                        dict(tile=[16,64]),dict(op="ListedKv"),dict(threads=128)]:
            recipe=deepcopy(original)
            rule=next(r for r in recipe["rules"] if r["op"]=="SplitKv")
            rule.update(changes)
            with self.assertRaises(ValueError):
                catalog(recipe)


if __name__=="__main__":
    unittest.main()
