from gensim.models import Word2Vec
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 1️⃣ 准备一个“极小语料”（你可以自己改）
sentences = [
    ["dog", "bark", "pet"],
    ["cat", "meow", "pet"],
    ["dog", "cat", "pet"],
    ["dog", "animal", "loyal"],
    ["cat", "animal", "cute"],
    ["lion", "animal", "wild"],
    ["tiger", "animal", "wild"],
    ["car", "drive", "road"],
    ["bus", "drive", "road"],
]


# 2️⃣ 训练 word2vec（核心！）
model = Word2Vec(
    sentences,
    vector_size=100,   # 向量维度
    window=2,
    min_count=1,
    workers=1
)

# 3️⃣ 取一些词出来观察
words = ["king", "queen", "man", "woman", "dog", "cat"]

vectors = [model.wv[word] for word in words]

# 4️⃣ 降维（50维 → 2维，方便画图）
pca = PCA(n_components=2)
result = pca.fit_transform(vectors)

# 5️⃣ 画图
plt.figure()
for i, word in enumerate(words):
    x, y = result[i]
    plt.scatter(x, y)
    plt.text(x, y, word)

plt.title("Word2Vec Visualization")
plt.show()