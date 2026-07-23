import os

dirs = [
    'src',
    'src/preprocessing',
    'src/models',
    'src/training',
    'src/evaluation'
]

for d in dirs:
    os.makedirs(d, exist_ok=True)
    init_file = os.path.join(d, '__init__.py')
    if not os.path.exists(init_file):
        open(init_file, 'w').close()
        print(f"Created {init_file}")