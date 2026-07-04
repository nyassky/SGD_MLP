import numpy as np
import torch

class CustomSGD:

	def __init__(self, params, lr=0.01, momentum=0.0):
		if lr < 0:
			raise ValueError(f'lr должен быть >= 0, получено {lr}')
		if not 0.0 <= momentum < 1.0:
			raise ValueError(f'momentum должен быть в [0, 1)')
		
		# Повторяем структуру torch.optim:
		# param_groups - список групп параметров
		self.param_groups = [{
			'params': list(params),
			'lr': lr,
			'momentum': momentum
		}]

		#state - словарь вспомогательных данных для каждого параметра
		self.state = {}

	def zero_grad(self):
		for group in self.param_groups:
			for p in group['params']:
				if p.grad is not None:
					p.grad.zero_()
	
	def step(self):
		for group in self.param_groups:
			lr = group['lr']
			momentum = group['momentum']

			for p in group['params']:
				if p.grad is None:
					continue
				
				grad_np = p.grad.detach().numpy().copy()
				w_np = p.data.numpy().copy()

				if id(p) not in self.state:
					self.state[id(p)] = {}

				param_state = self.state[id(p)]

				if momentum > 0:
					if 'velocity' not in param_state:
						param_state['velocity'] = np.zeros_like(w_np)

					v = param_state['velocity']

					v = momentum * v + lr * grad_np
					param_state['velocity'] = v

					w_np -= v
				else:
					w_np -= lr * grad_np

				p.data.copy_(torch.from_numpy(w_np))


