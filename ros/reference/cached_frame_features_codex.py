"""Reuse identical eval-mode per-frame CNN features; LSTM still evaluates the full 16-frame window."""
import types
import torch

def install(net):
 cache={'images':None,'features':None,'hits':0,'misses':0}
 original=net.forward
 @torch.inference_mode()
 def forward(self,x):
  assert not self.training,'Feature reuse is inference-only'
  reuse=(cache['images'] is not None and x.shape==cache['images'].shape and torch.equal(x[:,:-1],cache['images'][:,1:]))
  if reuse:
   new=self.v2_layer(x[:,-1]);features=torch.cat((cache['features'][:,1:],new.unsqueeze(1)),dim=1);cache['hits']+=1
  else:
   features=torch.empty((x.shape[0],x.shape[1],1280),device=x.device,dtype=x.dtype)
   for t in range(x.shape[1]):features[:,t]=self.v2_layer(x[:,t])
   cache['misses']+=1
  lstm_out,_=self.lstm(features);out=self.output_layer(lstm_out).mean(dim=1)
  cache['images']=x.detach().clone();cache['features']=features.detach();return out
 net.forward=types.MethodType(forward,net);net._codex_feature_cache=cache;return original
