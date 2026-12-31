"""Check or recover the split GitHub backup without overwriting existing files."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import tarfile


class Parts(io.RawIOBase):
    def __init__(self, paths):
        self.paths = iter(paths)
        self.part = None

    def readable(self):
        return True

    def readinto(self, buf):
        while True:
            if self.part is None:
                path = next(self.paths, None)
                if path is None:
                    return 0
                self.part = path.open("rb")
            n = self.part.readinto(buf)
            if n:
                return n
            self.part.close()
            self.part = None

    def close(self):
        if self.part:
            self.part.close()
        super().close()


def verify(folder, *, compare=None, restore=None):
    entries = (folder/"SHA256SUMS").read_text().splitlines()
    if not entries:
        raise ValueError("Manifest has no parts")
    paths=[]
    for idx,line in enumerate(entries,1):
        digest,name=line.split()
        if name!=f"project.tar.gz.{idx:03d}":
            raise ValueError("Unexpected archive order")
        path=folder/name
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError(f"Checksum mismatch in {name}")
        paths.append(path)
    if restore:
        restore.mkdir(parents=True,exist_ok=False)
    count=total=0
    with io.BufferedReader(Parts(paths),1024**2) as source, gzip.GzipFile(fileobj=source) as z:
        with tarfile.open(fileobj=z,mode="r|",bufsize=1024**2) as archive:
            for item in archive:
                if not item.isfile() or ":" in item.name or "\\" in item.name:
                    raise ValueError(f"Unexpected entry {item.name}")
                root=(restore or compare or Path.cwd()).resolve()
                dst=(root/item.name).resolve()
                if not dst.is_relative_to(root):
                    raise ValueError("Entry outside project")
                content=archive.extractfile(item)
                if restore:
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    with dst.open("xb") as f:
                        while chunk:=content.read(1024**2):
                            f.write(chunk)
                elif compare:
                    with dst.open("rb") as f:
                        while chunk:=content.read(1024**2):
                            if f.read(len(chunk))!=chunk:
                                raise ValueError(f"Content differs for {item.name}")
                        if f.read(1):
                            raise ValueError(f"Size differs for {item.name}")
                else:
                    while content.read(1024**2):
                        pass
                count+=1
                total+=item.size
        # Consume trailing padding to check the gzip CRC.
        while z.read(1024**2):
            pass
    return dict(parts=len(paths),files=count,bytes=total)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path,nargs="?",default=Path("backup-data"))
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--compare",type=Path)
    mode.add_argument("--restore",type=Path)
    a=p.parse_args()
    print(verify(a.folder,compare=a.compare,restore=a.restore))
