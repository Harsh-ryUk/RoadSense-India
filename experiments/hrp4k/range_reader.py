"""Seekable, bounded HTTP range reader for public archives."""
from collections import OrderedDict
import io,requests
class RangeReader(io.RawIOBase):
 def __init__(self,url,chunk_size=8*1024*1024,cache_chunks=4):
  super().__init__();self.url=url;self.chunk_size=chunk_size;self.cache_chunks=cache_chunks;self.pos=0;self.cache=OrderedDict();self.session=requests.Session()
  r=self.session.get(url,headers={'Range':'bytes=0-0'},timeout=60);r.raise_for_status()
  if r.status_code!=206 or not r.headers.get('Content-Range','').startswith('bytes 0-0/'):raise IOError('Server does not support byte ranges')
  self.size=int(r.headers['Content-Range'].split('/')[-1])
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  p=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset if whence==2 else -1
  if p<0:raise ValueError('Invalid seek')
  self.pos=p;return p
 def read(self,n=-1):
  if n<0:n=self.size-self.pos
  n=max(0,min(n,self.size-self.pos));out=bytearray()
  while len(out)<n:
   index=self.pos//self.chunk_size
   if index not in self.cache:
    start=index*self.chunk_size;end=min(self.size-1,start+self.chunk_size-1);r=self.session.get(self.url,headers={'Range':f'bytes={start}-{end}'},timeout=180);r.raise_for_status()
    if r.status_code!=206 or r.headers.get('Content-Range','')!=f'bytes {start}-{end}/{self.size}' or len(r.content)!=end-start+1:raise IOError('Incorrect HTTP range response')
    self.cache[index]=r.content
    if len(self.cache)>self.cache_chunks:self.cache.popitem(last=False)
   self.cache.move_to_end(index);buf=self.cache[index];at=self.pos%self.chunk_size;part=buf[at:at+n-len(out)];out.extend(part);self.pos+=len(part)
  return bytes(out)
 def close(self):
  if not self.closed:self.session.close()
  super().close()
