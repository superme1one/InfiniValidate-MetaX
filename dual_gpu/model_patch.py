import hashlib
PRIMARY=17408;PEER=15360
def pairs():
 return [
 ('g[d]=allocate(d,ROWS*2*I*2);s[d]=allocate(d,ROWS*I*2);','size_t n=d?PEER_ROWS:PRIMARY_ROWS;g[d]=allocate(d,n*2*I*2);s[d]=allocate(d,n*I*2);'),
 ('x1=allocate(1,ROWS*H*2);y1=allocate(1,ROWS*H*2);','x1=allocate(1,PEER_ROWS*H*2);y1=allocate(1,PEER_ROWS*H*2);'),
 ('input->data()+ROWS*H*2,0,ROWS*H*2','input->data()+PRIMARY_ROWS*H*2,0,PEER_ROWS*H*2'),
 ('for(int d=1;d>=0;--d){pair_ok(a.set(d),"set_compute");','for(int d=1;d>=0;--d){size_t n=d?PEER_ROWS:PRIMARY_ROWS;pair_ok(a.set(d),"set_compute");'),
 ('2*I,ROWS,H,&alpha','2*I,n,H,&alpha'),
 ('s[d],ROWS*I*2,g[d],ROWS*2*I*2,ROWS,','s[d],n*I*2,g[d],n*2*I*2,unsigned(n),'),
 ('H,ROWS,I,&alpha','H,n,I,&alpha'),
 ('output->data()+ROWS*H*2,0,y1,1,ROWS*H*2','output->data()+PRIMARY_ROWS*H*2,0,y1,1,PEER_ROWS*H*2')]
def patch(b):
 s=b.decode()
 for old,new in pairs():assert s.count(old)==1,old;s=s.replace(old,new,1)
 return s.encode()
def restore(b):
 s=b.decode()
 for old,new in reversed(pairs()):assert s.count(new)==1;s=s.replace(new,old,1)
 return s.encode()
def policy(b):
 old='static_assert(ROWS==16384 && MIRROR_BYTES==11406409728ULL);';new=old+'\nconstexpr size_t PRIMARY_ROWS=17408,PEER_ROWS=15360;\nstatic_assert(PRIMARY_ROWS+PEER_ROWS==B*S && PRIMARY_ROWS%256==0 && PEER_ROWS%256==0);'
 assert b.count(old.encode())==1;return b.replace(old.encode(),new.encode(),1)

