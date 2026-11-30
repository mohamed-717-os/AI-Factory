# AI-Factory
Here I'm trying to implement small versions of the algorithms I learn in my journey in AI and NLP.

## File structure:
```
.
├── requirements.txt
├── warm_up
│   ├── Linear_Regression.ipynb
│   └── Logistic_Regression.ipynb
└── nn
    ├── engine.py
    ├── nn.py
    └── test.py
```
In the `warm_up/` directory, I implement the Linear Regression and Logistic Regression algorithms.
In the `nn/` directory, I follow the playlist [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) by Andrej Karpathy, where I watch the full video and then implement the code in my own way.

## How to run the code:
1. Clone the repository
```
git clone https://github.com/mohamed-717-os/AI-Factory
```

2. Install the requirements:
```bash
cd AI-Factory
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

3. Run tests:
```bash
pytest nn/test.py
```

4. You now can remove all my code and implement your own version ;)
- Remove the file contents and implement what makes the tests green.

## License
This project is licensed under the MIT License
