from pathlib import Path
import json
import tempfile
import types
import sys
import unittest
from unittest.mock import patch
import numpy as np
import torch
import yaml
from PIL import Image
from src.utils.config import load_config, Config
from src.utils.cache_fingerprint import check_manifest, require_complete_cache
from src.data.dataset import RaceDataset, validate_cache_sample
from src.data.kfold_dataset import KFoldRaceDataset
from src.preprocess.ner_extractor import KeywordExtractor, SemanticUnitExtractor
from src.preprocess import run_preprocess as pp
from src.preprocess import ocr_extractor
from src.utils.kfold import generate_kfold_split
from statistical_test import align_folds, load_scores, load_race_from_kfold
from src.models.race_model import RACEModel
from src.models.losses import RACELoss
from src.data.collate import build_dataloader
from train import build_ablation

class FakeClip:
    def __init__(self,*a,**kw): self.d_clip=512
    def encode_text(self,texts):
        return np.stack([np.random.default_rng(sum(map(ord,t))).normal(size=512).astype('float32') for t in texts]) if texts else np.zeros((0,512),np.float32)
    def encode_image(self,imgs):
        return np.ones((len(imgs),512),np.float32)
class FakeRegion:
    def __init__(self,*a,**kw): pass
    def detect(self,imgs):
        res=(np.array([[0,0,10,10]],np.float32),np.array([0.9],np.float32))
        return [res for _ in imgs] if isinstance(imgs,list) else res
    def crop_regions(self,img,boxes): return [img.crop(tuple(b)) for b in boxes]
class FakeNER:
    def __init__(self,*a,**kw): pass
    def extract(self,t):
        return [self.extract(x) for x in t] if isinstance(t,list) else ([t.split()[0]] if t.strip() else [])
class FakeOCR:
    def __init__(self,*a,**kw): pass
    def extract(self,p): return []
    def concat_text(self,b): return ''

class Tests(unittest.TestCase):
    def test_chinese_tfidf_pickle(self):
        fake_jieba=types.SimpleNamespace(cut=lambda t:t.split())
        with patch.dict(sys.modules,{'jieba':fake_jieba}), tempfile.TemporaryDirectory() as td:
            kw=KeywordExtractor('zh',['北京 新闻','上海 体育']);kw.fit_scope='train'
            p=Path(td)/'tfidf.joblib';kw.save(p)
            again=KeywordExtractor.load(p,'zh')
            self.assertEqual(kw.extract('北京 体育',5),again.extract('北京 体育',5))
            self.assertEqual(again.fit_scope,'train')
            with self.assertRaises(ValueError):KeywordExtractor.load(p,'en')

    def test_missing_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'features').mkdir();(p/'features'/'x.npz').touch()
            with self.assertRaises(RuntimeError):check_manifest(p,{'sha1':'x'})

    def test_full_pipeline_and_fold_transfer(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); cfg_path=root/'cfg.yaml'
            cfg_path.write_text(yaml.safe_dump({'project':{'device':'cpu'},'paths':{'data_dir':str(root/'data'),'cache_dir':str(root/'cache'),'log_dir':str(root/'logs'),'ckpt_dir':str(root/'ckpt')},'train':{'epochs':1,'batch_size':4,'use_tqdm':False},'data':{'dataset':'Twitter'}}))
            cfg=load_config(cfg_path)
            items={}
            for i in range(20):
                sid=f's{i:02d}';items[sid]={'caption':f'news token{i} context','image_path':f'{sid}.png','label':i%2}
            for dataset in ('Twitter','Fakeddit'):
                dr=cfg.dataset_dir(dataset);dr.mkdir(parents=True)
                for item in items.values():Image.new('RGB',(20,20)).save(dr/item['image_path'])
                cfg.json_path(dataset).write_text(json.dumps(items))
            with patch.object(Config,'validate_pretrained',return_value=[]),patch.object(pp,'CLIPEncoder',FakeClip),patch.object(pp,'FasterRCNNExtractor',FakeRegion),patch.object(pp,'NERExtractor',FakeNER),patch.object(ocr_extractor,'OCRExtractor',FakeOCR):
                pp.process_dataset('Twitter',str(cfg_path))
                cache=cfg.cache_dir('Twitter')
                manifest=require_complete_cache(cache,cfg,'Twitter',training=True)
                self.assertEqual(manifest['extra']['total'],20)
                mapping=json.loads((cache/'split.json').read_text())
                self.assertEqual([list(mapping.values()).count(s) for s in ('train','val','test')],[16,2,2])
                kw=KeywordExtractor.load(cache/'tfidf.joblib','en')
                for sid,s in mapping.items():
                    if s!='train':self.assertNotIn('token'+str(int(sid[1:])),kw.vocab)
                pp.process_dataset('Twitter',str(cfg_path))
                self.assertEqual(json.loads((cache/'stats.json').read_text())['skipped'],20)
                with self.assertRaises(RuntimeError): pp.process_dataset('Twitter',str(cfg_path),force_split=True)
                (cfg.dataset_dir('Twitter')/'s01.png').unlink()
                keys=['s00','s01','s02','s03']; feat=root/'bad'/'features';meta=root/'bad'/'meta'
                fail=pp.process_samples_batch(keys,[items[k] for k in keys],['train']*4,{'dataset':'Twitter','clip':FakeClip(),'frcnn':FakeRegion(),'ocr':FakeOCR(),'units':SemanticUnitExtractor(FakeNER(),kw)},cfg,feat,meta)
                self.assertEqual(fail,['s01'])
                self.assertEqual(validate_cache_sample(feat/'s02.npz',512,meta/'s02.json',0),0)
                self.assertEqual(validate_cache_sample(feat/'s03.npz',512,meta/'s03.json',1),1)
                Image.new('RGB',(20,20)).save(cfg.dataset_dir('Twitter')/'s01.png')
                generate_kfold_split(cache,k=2,val_of_total=.1)
                with self.assertRaises(FileNotFoundError): KFoldRaceDataset(cache,'train',512,fold=0)
                foldroot=cache/'kfold'/'cache_fold0';foldsplit=cache/'kfold'/'split_fold0.json'
                pp.process_dataset('Twitter',str(cfg_path),cache_out=str(foldroot),split_override=str(foldsplit))
                ds=KFoldRaceDataset(cache,'train',512,fold=0)
                self.assertEqual(len(ds),8)
                import train, evaluate, sensitivity_analysis
                with patch.object(sys,'argv',['train.py','--config',str(cfg_path)]): train.main()
                ckpt=Path(cfg.paths.ckpt_dir)/'Twitter'/'full'/'best.pt'
                self.assertTrue(ckpt.exists())
                with patch.object(sys,'argv',['evaluate.py','--config',str(cfg_path)]): evaluate.main()
                row=sensitivity_analysis.run_one(cfg,'delta',0.6,torch.device('cpu'),False)
                resumed=sensitivity_analysis.run_one(cfg,'delta',0.6,torch.device('cpu'),True)
                self.assertEqual(row,resumed)
                pp.process_dataset('Fakeddit',str(cfg_path))
                target=cfg.cache_dir('Fakeddit');transfer=root/'transfer'
                before=(target/'cache_manifest.json').read_bytes()
                pp.process_dataset('Fakeddit',str(cfg_path),tfidf_from=str(cache/'tfidf.joblib'),cache_out=str(transfer))
                self.assertEqual(before,(target/'cache_manifest.json').read_bytes())
                self.assertIsNotNone(require_complete_cache(transfer)['fingerprint']['tfidf_external_sha256'])
                import test_new_dataset
                with patch.object(sys,'argv',['test_new_dataset.py','--ckpt',str(ckpt),'--test_cache',str(transfer),'--config',str(cfg_path)]):test_new_dataset.main()
                self.assertTrue((transfer/'transfer_result.json').exists())
                p=cache/'meta'/'s00.json';m=json.loads(p.read_text());m['label']=1-m['label'];p.write_text(json.dumps(m))
                with self.assertRaises(RuntimeError):RaceDataset(cache,mapping['s00'],512)
                m['label']=1-m['label'];p.write_text(json.dumps(m))
                batch=next(iter(build_dataloader(RaceDataset(cache,'train',512),4,False)))
                for tag in cfg.ablation_names():
                    ab=build_ablation(cfg,tag);model=RACEModel(ablation=ab)
                    out=model(batch)
                    loss=RACELoss()(out['logit'],batch['label'],out['c_ij'],out['pair_mask'],out['s_c'],out['has_local'],use_align=ab.use_align,use_conflict=ab.use_conflict)['loss']
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
    def test_stats_pair_ids(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'s.csv';p.write_text('model,acc\nRACE,0.9\nIDIE,0.8\nRACE,0.91\nIDIE,0.82\n')
            scores=load_scores(p)
            self.assertEqual(align_folds(scores['RACE'],scores['IDIE'],True)[0],['p1','p2'])
            with self.assertRaises(ValueError):align_folds(scores['RACE'],scores['IDIE'])
            p=Path(td)/'fold.json';p.write_text(json.dumps({'fold_ids':['fold0','fold2'],'metrics':{'Acc':{'all':[0.9,0.8]}}}))
            self.assertEqual(load_race_from_kfold(p),{'fold0':0.9,'fold2':0.8})

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
