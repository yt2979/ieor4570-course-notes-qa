import hashlib
import io
import json
import tarfile
import pytest
from scripts.prepare_corpus import install_archive

def archive(tmp_path,name,payload):
    path=tmp_path/'source.tar.gz'
    with tarfile.open(path,'w:gz') as stream:
        info=tarfile.TarInfo(name);info.size=len(payload)
        stream.addfile(info,io.BytesIO(payload))
    return path

def test_rejects_tampered_course_artifact(tmp_path):
    path=archive(tmp_path,'corpus/manifest.json',b'{}')
    with pytest.raises(ValueError,match='checksum'):
        install_archive(path,tmp_path/'out',{'sha256':'bad','corpus_version':'v1'})

def test_rejects_archive_escape(tmp_path):
    path=archive(tmp_path,'../outside',b'bad')
    with pytest.raises(ValueError,match='invalid source path'):
        install_archive(path,tmp_path/'out',{'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'corpus_version':'v1'})

def test_accepts_expected_manifest_version(tmp_path):
    payload=json.dumps({'corpus_version':'v1'}).encode()
    path=archive(tmp_path,'corpus/manifest.json',payload)
    assert install_archive(path,tmp_path/'out',{'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'corpus_version':'v1'})['corpus_version']=='v1'
