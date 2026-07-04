import torch.nn as nn

class MLP(nn.Module):
	def __init__(self, input_size = 5000, hidden1 = 256, hidden2 = 128, output_size = 22):
		super().__init__()

		self.fc1 = nn.Linear(input_size, hidden1)
		self.fc2 = nn.Linear(hidden1, hidden2)
		self.fc3 = nn.Linear(hidden2, output_size)

		self.relu = nn.ReLU()
	
	def forward(self, x):
		x = self.relu(self.fc1(x))
		x = self.relu(self.fc2(x))
		x = self.fc3(x)
		return x