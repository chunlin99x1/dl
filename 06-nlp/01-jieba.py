import warnings
# jieba 0.42.1 源码中的正则未用原始字符串，Python 3.12 首次编译时会报 SyntaxWarning，无害，过滤掉
warnings.filterwarnings("ignore", category=SyntaxWarning, message="invalid escape sequence")

import jieba
# jieba 有多种分词模式

# 1 精确模式

text  = "小明毕业于北京大学计算机系"

words = jieba.cut(text) # 返回的是一个生成器
for word in words:
    print(word)


# lcut ['小明', '毕业', '于', '北京大学', '计算机系']
words = jieba.lcut(text) # 返回的是一个列表
print(words)


# 2 全模式    把句子中所有的可以成 词源的词都扫描出来
words = jieba.cut(text,cut_all=True)
for word in words:
    print(word)

# 3 搜索引擎模式  在精确模式的基础上 对长词进一步切分

words = jieba.lcut_for_search(text)  # 在精确模式基础上对长词再细切，提高召回率，适合搜索引擎建倒排索引
print(words) # ['小明', '毕业', '于', '北京', '大学', '北京大学', '计算', '算机', '计算机', '计算机系']

# 自定义词表
jieba.load_userdict("user_dict.txt")


words_list = jieba.lcut("随着云计算技术的普及，越来越多企业开始采用云原生架构来部署服务，并借助大模型能力提升智能化水平，实现业务流程的自动化与智能决策。")
print(words_list)