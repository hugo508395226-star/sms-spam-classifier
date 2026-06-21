import os
import io
import re
import csv
import zipfile
import random
import requests
import pandas as pd
from config import (
    DATA_DIR, UCI_URL, UCI_FILE, BILINGUAL_CSV, CHINESE_CSV,
    CN_HAM_COUNT, CN_SPAM_COUNT
)

random.seed(42)

HAM_TEMPLATES = {
    'work': {
        'templates': [
            '{boss}，{meeting}的会议改到{time}了',
            '今天下午{activity}，请提前准备',
            '明天{time}在{place}{activity}，收到回复',
            '{boss}说下周的{project}进展如何',
            '请大家{time}前提交{report}',
            '{project}方案已发{channel}，请查收',
            '周五{activity}，大家别忘了',
            '{boss}临时有事，会议推迟到{time}',
            '这个月的{report}明天之前交',
            '帮我改一下{project}的{part}，明天要给客户看',
            '刚和客户沟通了{project}的需求变更，晚点发邮件',
            '明天{time}面试候选人，{boss}你有空参加吗',
            '工作周报已发{channel}，请各位查收一下',
            '下周{time}要到{place}出差，帮我订{thing}',
            '刚才电话会议上说的{point}，我整理好了发给大家',
        ],
        'pools': {
            'boss': ['王总', '李经理', '张总', '刘主管', '陈主任', '赵总', '周经理', '杨总监', '马哥'],
            'meeting': ['项目评审会', '周例会', '部门会', '复盘会', '启动会', '需求会', '月度总结', '技术分享'],
            'time': ['下午三点', '上午十点', '明天两点', '周四上午', '周五下午', '今晚七点', '明早九点', '十点半'],
            'activity': ['团建活动', '培训', '分享会', '总结会', '头脑风暴', '聚餐', '项目验收'],
            'place': ['会议室B', '大会议室', '三楼', '801', '培训室', '大厅', '楼下咖啡厅', '客户现场'],
            'project': ['Q2规划', '商城项目', '数据平台', '用户系统', '重构方案', '小程序', '后台管理系统'],
            'report': ['周报', '月报', '绩效自评', '项目总结', '述职报告', '测试报告', '需求文档'],
            'channel': ['邮件了', '企业微信了', '钉钉了', '内网了', '群里了'],
            'part': ['首页', '接口文档', '数据库设计', 'UI稿', '测试用例', '部署脚本'],
            'thing': ['机票', '酒店', '会议室', '设备'],
            'point': ['几个问题', '几点建议', '讨论结果', '修改意见'],
        },
    },
    'family': {
        'templates': [
            '妈我今天{meal}回家吃饭',
            '爸{activity}注意身体',
            '周末回家{activity}',
            '这个月的生活费收到了，{amount}元',
            '家里{thing}坏了，找人来修一下',
            '你{relative}最近身体{condition}',
            '{relative}让问你什么时候回家',
            '{activity}的时候给家里打个电话',
            '孩子{child_thing}了，老师让家长明天去学校',
            '今年过年{plan}，你要不要一起',
            '家里寄了{stuff}过来，大概{delivery_time}到',
            '你这个月{expense}够不够用，我再给你转{amount}',
            '明天记得去{errand}，别又忘了',
        ],
        'pools': {
            'meal': ['晚上', '中午', '不', '加班不', '带朋友回来'],
            'activity': ['加班', '出差', '上班', '锻炼', '忙', '辛苦'],
            'amount': ['两千', '三千', '一千五', '两千五', '五百', '一千'],
            'thing': ['热水器', '空调', '水管', '门锁', '灯', '马桶', '燃气灶'],
            'relative': ['奶奶', '爷爷', '姑姑', '舅舅', '姨妈', '大伯'],
            'condition': ['不太好', '挺好的', '好多了', '还行', '稳定了'],
            'child_thing': ['发烧', '考试成绩出来了', '和同学打架', '要开家长会'],
            'plan': ['回老家', '去旅游', '在家休息', '走亲戚'],
            'stuff': ['土特产', '衣服', '吃的', '药'],
            'delivery_time': ['后天', '这周末', '下周一二', '三天后'],
            'expense': ['生活费', '房租', '零花钱'],
            'errand': ['交电费', '交水费', '取快递', '买菜'],
        },
    },
    'delivery': {
        'templates': [
            '您的快递已到{location}，取件码{code}',
            '【{company}】快递员{name}正在派送，请保持电话畅通',
            '您的包裹已放入{location}快递柜，取件码{code}',
            '快递已签收，如有问题请联系{contact}',
            '{company}快递，您的包裹到了，请到{location}领取',
        ],
        'pools': {
            'location': ['小区门口', '菜鸟驿站', '丰巢柜', '传达室', '北门', '单位前台'],
            'code': ['4821', '7309', '1567', '9842', '3056', '6198', '2473', '5180'],
            'company': ['顺丰', '中通', '圆通', '韵达', '申通', '京东', '极兔'],
            'name': ['张师傅', '李师傅', '王师傅', '刘师傅', '小陈'],
            'contact': ['95338', '95311', '官方客服', '在线客服'],
        },
    },
    'verify_code': {
        'templates': [
            '您的验证码是{code}，有效期{minutes}分钟',
            '【{org}】验证码{code}，请勿泄露',
            '验证码{code}，正在{action}，若非本人操作请忽略',
            '您的{action}验证码为{code}，{minutes}分钟内有效',
            '{code}为本次{action}验证码，请尽快输入',
        ],
        'pools': {
            'code': ['384921', '729104', '156398', '492705', '837266', '510492'],
            'minutes': ['5', '10', '15', '30', '3'],
            'org': ['支付宝', '微信', '中国移动', '中国联通', '中国电信', '淘宝', '京东', '招商银行'],
            'action': ['登录', '注册', '修改密码', '绑定手机', '注销账户', '支付', '找回密码'],
        },
    },
    'bank': {
        'templates': [
            '您尾号{tail}的银行卡{action}人民币{amount}元',
            '【{bank}】尾号{tail}{action}{amount}元',
            '您的信用卡账单已生成，应还{amount}元',
            '尾号{tail}{action}{amount}元，余额{balance}元',
        ],
        'pools': {
            'tail': ['2387', '5901', '4162', '8734', '1029'],
            'action': ['转入', '支出', '消费', '代扣'],
            'amount': ['1000', '200', '5800', '350', '88.5', '15000', '299', '50000'],
            'bank': ['工商银行', '建设银行', '农业银行', '中国银行', '招商银行', '交通银行'],
            'balance': ['35280.5', '12000', '8900', '650', '200000', '15600'],
        },
    },
    'social': {
        'templates': [
            '{when}一起{activity}吗？{place}见',
            '好久不见{friend}，{when}聚聚？',
            '在吗？有个{thing}想问问你',
            '{friend}最近{status}，一起出来{activity}吧',
            '好的收到，{time}准时到',
            '这个{when}你有安排吗{friend}，一起出来{activity}',
            '生日快乐{friend}！{time}在老地方等你',
            '今晚{activity_group}缺人，你来不来',
        ],
        'pools': {
            'when': ['周末', '今晚', '明天', '这周六', '下周三', '周五晚上', '下周'],
            'activity': ['吃饭', '看电影', '打球', '逛街', '喝咖啡', '爬山', '唱K', '密室逃脱'],
            'place': ['老地方', '万达', '市中心', '学校附近', '地铁站', '新开的商场'],
            'friend': ['兄弟', '姐妹', '老铁', '同学', '哥们', '老乡'],
            'thing': ['事', '问题', '事情', '技术问题', '急事', '小事'],
            'status': ['怎么样', '还好吗', '挺好的', '忙什么呢', '混得不错吧'],
            'time': ['晚上七点', '下午三点', '中午十二点', '九点半', '六点'],
            'activity_group': ['球局', '饭局', '牌局', 'KTV局', '宵夜局'],
        },
    },
    'notification': {
        'templates': [
            '【{org}通知】{content}',
            '关于{content}的通知，请查看群公告',
            '各位{group}，{content}',
            '提醒：{content}，请提前准备',
            '温馨提示：{content}',
        ],
        'pools': {
            'org': ['公司', '学校', '社区', '物业', '教务处', '行政部', '业委会'],
            'content': [
                '明天下午停电检修', '本周五下午放假', '会议室预约系统上线',
                '消防演习通知', '体检安排', '住房公积金调整',
                '办公楼电梯维护', '网络升级通知', '停车场临时关闭',
                '明天起食堂装修，午餐自行解决', '门禁系统升级，需重新录入人脸',
            ],
            'group': ['同事', '居民', '同学', '家长', '社员', '群友'],
        },
    },
    'shopping': {
        'templates': [
            '亲，{product}还有货吗',
            '老板，这个{product}能便宜点吗',
            '我刚下单了{product}，地址是{address}，什么时候发货',
            '上个月买的{product}今天才收到，打开发现{issue}',
            '帮我看看这个{product}还有{color}的吗',
            '我买的{product}尺码不太对，能换{size}吗',
            '你好，{product}的物流单号是多少',
            '昨天买的{product}收到了很不错，再买一件给朋友',
        ],
        'pools': {
            'product': ['衣服', '鞋子', '手机壳', '零食', '书', '充电器', '面膜',
                       '洗发水', '猫粮', '耳机', '键盘', '水杯', '台灯', '书包'],
            'address': ['公司', '家里', '学校', '菜鸟驿站'],
            'issue': ['有点瑕疵', '颜色不对', '少了一个配件', '包装破损了'],
            'color': ['黑色', '白色', '蓝色', '粉色', '灰色'],
            'size': ['M号', 'L号', '大一号', '小一号', '均码'],
        },
    },
    'food': {
        'templates': [
            '帮我带份{food}回来',
            '中午吃{restaurant}怎么样，好久没吃了',
            '今天{restaurant}做活动{deal}，要不要拼单',
            '家里没菜了，下班路上买点{ingredient}回来吧',
            '明天的{meal_type}要不要我{action}',
            '晚上点个外卖吧，你想吃{cuisine}还是{cuisine2}',
        ],
        'pools': {
            'food': ['黄焖鸡米饭', '麻辣烫', '盖浇饭', '牛肉面', '炒饭', '馄饨', '炸鸡'],
            'restaurant': ['食堂', '兰州拉面', '沙县小吃', '肯德基', '楼下的湘菜馆', '桂林米粉'],
            'deal': ['满30减10', '买一送一', '第二杯半价', '新用户立减5元'],
            'ingredient': ['青菜', '鸡蛋', '西红柿', '豆腐', '猪肉', '土豆'],
            'meal_type': ['午饭', '晚饭', '便当', '早餐'],
            'action': ['做', '带饭', '叫外卖', '煮面'],
            'cuisine': ['麻辣香锅', '烧烤', '日料', '披萨', '火锅冒菜'],
            'cuisine2': ['米线', '汉堡', '寿司', '煲仔饭', '螺蛳粉'],
        },
    },
    'study': {
        'templates': [
            '老师，{assignment}什么时候交',
            '同学们，{course}的{assignment}截止日期是{deadline}',
            '今天的作业是{homework}，明天上课抽查',
            '考试重点复习{chapter}这几章，大家注意',
            '请问{question}这道题怎么做，我算了好几遍都不对',
            '明天{exam_type}考试在{place}，带好身份证和准考证',
            '图书馆{seat_info}，要占座早点去',
        ],
        'pools': {
            'assignment': ['论文', '报告', '实验报告', '大作业', '课堂展示', '小组作业'],
            'course': ['高等数学', '英语', '数据结构', '概率论', '计算机基础', '线性代数'],
            'deadline': ['周五', '下周一', '本月底', '明天下午五点', '12月15号'],
            'homework': ['课后习题前三道', '第三章练习题', '编程题两道', '背诵第二单元单词'],
            'chapter': ['第四章和第五章', '六七章', '最后三章', '老师划的重点'],
            'question': ['第35页第4题', '第二个案例', '最后那个证明题', '实验二的第三问'],
            'exam_type': ['期末', '期中', '四六级', '补考', '机考'],
            'place': ['教学楼301', '综合楼502', '主楼报告厅', '机房B'],
            'seat_info': ['位置不太够', '周末人很多', '空调坏了', '在装修'],
        },
    },
    'biz_inquiry': {
        'templates': [
            '你好，想咨询一下你们{service}的{price_or_detail}',
            '请问{service}怎么收费的',
            '我想了解一下{service}的套餐和价格',
            '{greeting}，你们{service}还接单吗',
            '老板好，我需要{service}，方便发个报价吗',
            '朋友推荐说你们{service}做得好，想约个时间沟通',
            '你好我在网上看到你们{service}的广告，想详细了解',
            '请问{service}大概需要多长时间和多少钱',
            '你们{service}有{requirement}方案吗',
        ],
        'pools': {
            'service': ['婚庆策划', '装修', '摄影', '搬家', '月嫂', '家政保洁',
                       '婚礼跟拍', '婚纱照', '家具定制', '空调清洗', '钢琴培训',
                       '驾校培训', '瑜伽课', '健身私教', '法律咨询', '会计代账'],
            'price_or_detail': ['价格', '套餐', '具体情况', '费用', '报价', '收费方式'],
            'greeting': ['您好', '你好', '王姐', '李哥', '老板', '亲'],
            'requirement': ['预算两万以内的', '性价比高的', '周末能做的', '加急的', '简单的'],
        },
    },
}

SPAM_TEMPLATES = {
    'lottery': {
        'templates': [
            '恭喜您中奖获得{prize}，点击{url}领取',
            '【{org}】您好，您被抽中{prize}，请登录{url}认领',
            '恭喜！您是今天的{title}，{prize}等您拿，{url}',
            '中奖通知：{prize}，验证码{code}，{url}查看详情',
            '尊敬的{user}，您在本平台活动中获得{prize}',
            '恭喜您成为{org}第{count}位{title}，免费领取{prize}',
            '太幸运了！您的手机号被抽中{prize}，{url}',
            '紧急通知：您有一份{prize}未领取，今日过期',
        ],
        'pools': {
            'prize': ['苹果手机一部', '五万元现金', '港澳五日游', '新能源汽车一辆',
                     '笔记本电脑', '金条一根', '十万大奖', '豪华邮轮船票', '平板电脑',
                     '万元红包', '名牌手表', '新款手机'],
            'url': ['http://vip-lottery.cc', 'http://win8888.com', 'http://prize2025.top',
                    '点击链接领取', 'www.free-gift.biz', 'http://lucky-star.xyz'],
            'org': ['天猫', '京东', '腾讯', '支付宝', '中国好声音', '奔跑吧兄弟', '抖音'],
            'title': ['幸运用户', '锦鲤', '超级幸运星', 'VIP中奖者'],
            'code': ['6688', '8888', '1688', '6868'],
            'user': ['用户', 'VIP会员', '尊贵客户'],
            'count': ['第888位', '第666名', '第10000位'],
        },
    },
    'loan': {
        'templates': [
            '急需用钱？{loan_type}，最高{amount}万，{speed}到账',
            '纯信用贷款，{rate}低利息，额度{amount}万，无需抵押',
            '【{org}】您的预审批额度{amount}万已通过，{url}',
            '缺钱找我，{loan_type}{speed}下款，黑户也可',
            '免费办理大额信用卡，额度5到{amount}万，{speed}下卡',
            '{loan_type}无抵押无担保，{rate}利息，{amount}万当天放款',
            '年底资金紧张？{loan_type}帮您解决，{amount}万以内{description}',
            '个人{loan_type}，不限黑白户，{amount}万额度{url}',
        ],
        'pools': {
            'loan_type': ['无抵押信用贷', '小额贷款', '个人消费贷', '生意周转贷',
                         '快速贷款', '应急借款', '短期拆借'],
            'amount': ['5', '10', '20', '30', '50', '100', '300'],
            'speed': ['当天', '秒批', '最快30分钟', '两小时', '即刻', '10分钟'],
            'rate': ['万分之五', '0.02%', '0.03%', '超低', '全网最低'],
            'org': ['平安普惠', '宜信', '借呗', '微粒贷', '某银行信贷部', 'XX金融'],
            'url': ['http://loan-fast.top', 'www.quick-loan.cc', '点击申请', '扫码办理'],
            'description': ['秒批', '不看征信', '当天到账', '无需面签'],
        },
    },
    'gambling': {
        'templates': [
            '{casino}，{feature}，{amount}提现秒到',
            '真人视讯{casino}，{feature}，注册送{amount}',
            '线上{casino}开业大酬宾，{feature}',
            '体育赛事{casino}，{feature}，{url}',
            '{casino}全新上线，首存{amount}送{amount2}，{url}',
        ],
        'pools': {
            'casino': ['澳门威尼斯人', '皇冠赌场', '永利娱乐城', '新葡京', '银河娱乐',
                      'AG娱乐', '金沙娱乐场'],
            'feature': ['百家乐真人发牌', '体育下注赔率高', '老虎机爆奖率高',
                       '龙虎斗秒开奖', '时时彩全天开奖', 'BBIN真人视讯'],
            'amount': ['88', '188', '888', '100', '500', '1888'],
            'amount2': ['188', '288', '588', '1088'],
            'url': ['www.vip888.vip', 'http://casino-win.bet', '点击进入', 'http://bet365.vip'],
        },
    },
    'porn': {
        'templates': [
            '{content}直播，{url}观看',
            '深夜福利，{content}，{url}',
            '附近{content}已上线，{url}',
            '全新{content}平台，{feature}，{url}',
            '同城{content}邀你视频，{url}',
        ],
        'pools': {
            'content': ['美女', '真人', '私密', '激情', '性感女主播', '校花',
                       '嫩模', '少妇', '小姐姐', '御姐'],
            'url': ['http://live-hot.xyz', 'www.meinv888.top', '点击观看',
                    'www.night-live.cc', 'http://show2025.fun', 'www.yuepao.live'],
            'feature': ['免费试看', '一对一视频', '同城约会', '24小时在线'],
        },
    },
    'phishing': {
        'templates': [
            '您的{account}出现异常，请点击{url}验证',
            '【{org}】您的{account}已被锁定，{url}解冻',
            '系统检测到您的{account}存在风险，请{url}核实',
            '您的{account}即将过期，{url}更新信息',
            '温馨提示：您的{account}需要实名认证，否则将{consequence}',
            '【{org}】尊敬的客户，您的{account}积分即将清零，{url}兑换',
        ],
        'pools': {
            'account': ['银行卡', '支付宝账户', '微信账号', '社保卡', '医保账户', 'ETC卡',
                       '手机银行', '电子社保卡'],
            'url': ['http://verify-now.cc', 'www.account-check.top', '点击验证',
                    'http://bank-secure.xyz', 'www.verify2025.cc', '点这里处理'],
            'org': ['银行客服', '支付宝安全中心', '微信安全助手', '社保中心', '医保局',
                   '公安局', '税务局'],
            'consequence': ['无法使用', '被冻结', '影响征信', '无法报销'],
        },
    },
    'job_scam': {
        'templates': [
            '招聘{job}，日赚{amount}，{device}即可，{url}',
            '手机{job}，每天{amount}元，时间自由，{url}',
            '招{job}兼职，{amount}/天，{device}操作简单',
            '在家{job}赚钱，月入{amount}，{url}',
            '免费招聘{job}，不收任何费用，日结{amount}元',
            '高薪诚聘{job}，{amount}元/天，当天结算，靠谱',
            '宝妈学生都可以做的{job}，一部手机日赚{amount}',
        ],
        'pools': {
            'job': ['刷单员', '打字员', '客服', '点赞员', '评论员', '数据标注',
                   '短视频剪辑', '手工活', '试玩员', '问卷调查'],
            'amount': ['200', '300', '500', '800', '1000', '1500', '2000'],
            'device': ['手机', '电脑', '平板', '有网', '有手'],
            'url': ['http://job-easy.top', 'www.work-at-home.cc', '联系QQ', '加微信了解',
                    '扫码报名', '加群了解'],
        },
    },
    'ads_products': {
        'templates': [
            '正规{product}，量大优惠，{contact}',
            '专业{product}厂家直销，价格实惠，{contact}',
            '{product}特价处理，今日特惠，{contact}',
            '最新{product}代理商招募中，{contact}',
            '本公司长期供应{product}，{feature}，{contact}',
            '{product}清仓大甩卖，{discount}，{contact}',
        ],
        'pools': {
            'product': ['发票', '香烟', '白酒', '减肥药', '伟哥', 'A货手表',
                       '高仿包包', '壮阳保健品', '游戏外挂', '迷药', '仿真枪',
                       '窃听器', '定位器', '透视扑克', '麻将机解码器'],
            'contact': ['联系微信', '来电咨询', '加Q私聊', '电话188xxxx', '扫码看货'],
            'feature': ['质量保证', '货到付款', '全国包邮', '保密发货'],
            'discount': ['买一送一', '五折起', '全场半价', '满减优惠'],
        },
    },
    'free_trial': {
        'templates': [
            '免费领取{product}，{description}，{url}',
            '恭喜！你获得了免费试用{product}的资格，{url}',
            '{description}，免费送{product}，{url}',
            '限量{count}份{product}免费领，{url}',
            '转发本条到{share_target}，免费领取{product}',
            '新用户福利：免费领取{product}+{bonus}，{url}',
            '{product}免费体验活动，{description}，{url}',
            '不花一分钱{product}送到家，{url}了解详情',
        ],
        'pools': {
            'product': ['大礼包', '试用装', '护肤品套装', '净水器', '保健品',
                       '面膜', '口红', '茶叶', '床上用品四件套', '空气炸锅',
                       '扫地机器人', '智能手表', '蓝牙耳机'],
            'description': ['数量有限先到先得', '仅限今日', '每人限领一次',
                           '原价998现免费送', '厂家直销免费体验', '限时包邮'],
            'url': ['http://free-get.cc', 'www.lingqu.top', '点击领取', '扫码领取',
                    '填写地址即可', 'http://free-trial.xyz'],
            'count': ['100', '500', '1000', '最后50', '仅剩200'],
            'share_target': ['三个群', '朋友圈', '5个好友', '10个群'],
            'bonus': ['优惠券', '运费险', '精美礼品', '抽奖机会'],
        },
    },
    'discount_promo': {
        'templates': [
            '{brand}{activity}，{product}{discount}，{url}',
            '【{platform}】{product}今日{discount}，{url}',
            '最后{time_left}，{product}全场{discount}',
            '史低价！{product}{discount}，错过等一年',
            '内部价{product}，{discount}{url}',
            '厂家倒闭{product}清仓{discount}',
            '{brand}周年庆{discount}，{product}免费试用',
        ],
        'pools': {
            'brand': ['ANESSA', '兰蔻', '雅诗兰黛', 'SK-II', '五粮液', '茅台镇',
                     '福建安溪', '西湖龙井', '云南白药'],
            'activity': ['双十一特惠', '年度钜惠', '感恩回馈', '新店开业', '店庆活动'],
            'product': ['护肤品', '茶叶', '白酒', '床上用品', '数码配件', '保健品',
                       '服装', '鞋子', '包包'],
            'discount': ['一折起', '半价', '买一送二', '99元任选3件', '满200减100',
                        '低至3折', '免费试用', '立减500元'],
            'url': ['http://cheap-deal.top', 'www.huodong2025.cc', '点击抢购', '立即下单'],
            'platform': ['拼多多', '淘宝特卖', '京东秒杀', '唯品会'],
            'time_left': ['3小时', '今天', '这周末', '48小时', '最后一天'],
        },
    },
    'add_wechat': {
        'templates': [
            '加微信{reason}，{benefit}，微信号{wechat_id}',
            '扫码添加微信{benefit}，{reason}',
            '{greeting}加个微信吧，{reason}，{benefit}',
            '免费{service}，加微信{wechat_id}了解',
            '【{identity}】{greeting}，加微信{wechat_id}，{benefit}',
            '招代理，{benefit}，加微信{wechat_id}详聊',
        ],
        'pools': {
            'reason': ['聊聊天', '交流一下', '交个朋友', '互相学习', '认识一下',
                      '资源共享', '项目合作', '业务往来'],
            'benefit': ['每天发红包', '免费送资料', '有福利', '内推机会',
                       '免费咨询', '对接资源', '提供货源', '学赚钱方法'],
            'wechat_id': ['xx6688', 'vip188', 'fx168888', 'jk9999', 'laoban666'],
            'greeting': ['你好', '帅哥', '美女', '老板', '小姐姐', '亲爱的'],
            'service': ['法律咨询', '情感咨询', '健康顾问', '理财指导', '职业规划'],
            'identity': ['股票老师', '创业导师', '保险顾问', '房产中介', '留学顾问'],
        },
    },
    'health_scam': {
        'templates': [
            '{product}，{effect}，{url}',
            '老中医推荐：{product}，{effect}',
            '用了{product}之后，{testimonial}，{url}',
            '医院内部都在用的{product}，{effect}',
            '{product}国家专利产品，{effect}，{url}',
        ],
        'pools': {
            'product': ['神奇减肥药', '一洗黑洗发水', '祛斑霜', '丰胸精油',
                       '增发秘方', '壮阳补肾丸', '降糖茶', '降压贴', '颈椎治疗仪'],
            'effect': ['三天见效', '无效退款', '月瘦20斤', '彻底根治', '永不复发',
                      '纯天然无副作用', '一个疗程见效'],
            'url': ['http://health-miracle.cc', 'www.shenyao.top', '免费领取试用装', '加微信咨询'],
            'testimonial': ['三个月从180瘦到120', '失眠好了气色也好了',
                           '血糖从15降到6', '白头发全黑了'],
        },
    },
    'education_scam': {
        'templates': [
            '{cert_type}{service}，{feature}，{contact}',
            '急需{cert_type}？{feature}{contact}',
            '专业{service}，{feature}，不过全额退款',
            '{exam_type}{service}，{feature}',
        ],
        'pools': {
            'cert_type': ['学历证书', '职业资格证', '驾照', '英语四六级成绩单',
                         '会计证', '建造师证', '医师资格证'],
            'service': ['快速办理', '包过', '免考直出', '内部操作'],
            'feature': ['官网可查', '全国通用', '15天到手', '不过退款',
                       '内部渠道', '价格最低', '渠道稳定'],
            'contact': ['加微信xxx', 'QQ：123456', '电话138xxxxxxx'],
            'exam_type': ['公务员考试', '研究生考试', '雅思托福', '司法考试'],
        },
    },
    'investment_scam': {
        'templates': [
            '{product}稳赚不赔，{return_rate}收益，{url}',
            '内部消息：{stock}明天{trend}，{url}进群获取更多',
            '{product}，投{amount_in}赚{amount_out}，{url}',
            '金牌老师带你{product}，{return_rate}收益，{contact}',
            '新手福利，{product}体验金{amount_in}元免费领',
        ],
        'pools': {
            'product': ['区块链项目', '数字货币', '外汇黄金', '期货原油',
                       '股票配资', '原始股认购', '私募基金'],
            'return_rate': ['月收益30%', '年化200%', '稳赚不亏', '翻倍',
                          '日收益5%', '周收益20%'],
            'url': ['http://invest-rich.top', 'www.niugu2025.cc', '点击进群', '扫码注册'],
            'stock': ['某某科技', 'XX股份', '某只牛股', '一个票'],
            'trend': ['必涨', '涨停', '有大行情', '主力进场'],
            'amount_in': ['500', '1000', '5000', '10000'],
            'amount_out': ['5000', '20000', '50000', '10万'],
            'contact': ['加老师微信', '进VIP群', '关注公众号'],
        },
    },
    'wedding_renovation': {
        'templates': [
            '婚庆{service}，{feature}，{contact}',
            '装修{service}，{feature}，{contact}',
            '本地{service}，价格最低{feature}{contact}',
            '专业{service}团队，{feature}{contact}',
            '您有{service}需求吗？我们{feature}',
        ],
        'pools': {
            'service': ['一条龙', '策划', '布置', '跟拍', '司仪', '婚车租赁',
                       '全屋整装', '旧房翻新', '水电改造', '木工定制', '墙面刷新'],
            'feature': ['免费上门测量', '不满意不收费', '成品案例多', '价格透明',
                       '十年经验', '全市最低价', '口碑好', '质量三包'],
            'contact': ['电话138xxxx', '加微信看案例', '来电咨询', '免费报价'],
        },
    },
}


def _fill_template(category_pool):
    templates = category_pool['templates']
    pools = category_pool['pools']
    tpl = random.choice(templates)
    placeholders = re.findall(r'\{(\w+)\}', tpl)
    for ph in placeholders:
        if ph in pools:
            tpl = tpl.replace('{' + ph + '}', random.choice(pools[ph]), 1)
    return tpl


def generate_chinese_sms():
    ham_msgs, spam_msgs = [], []
    seen_ham, seen_spam = set(), set()

    ham_categories = list(HAM_TEMPLATES.values())
    attempts = 0
    while len(ham_msgs) < CN_HAM_COUNT and attempts < CN_HAM_COUNT * 5:
        cat = random.choice(ham_categories)
        msg = _fill_template(cat)
        if msg not in seen_ham:
            seen_ham.add(msg)
            ham_msgs.append({'label': 0, 'text': msg})
        attempts += 1

    spam_categories = list(SPAM_TEMPLATES.values())
    attempts = 0
    while len(spam_msgs) < CN_SPAM_COUNT and attempts < CN_SPAM_COUNT * 5:
        cat = random.choice(spam_categories)
        msg = _fill_template(cat)
        if msg not in seen_spam:
            seen_spam.add(msg)
            spam_msgs.append({'label': 1, 'text': msg})
        attempts += 1

    df = pd.DataFrame(ham_msgs + spam_msgs)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(CHINESE_CSV, index=False, encoding='utf-8-sig')
    print(f"生成中文短信: {len(ham_msgs)}正常 + {len(spam_msgs)}垃圾 ({len(df)}条)")
    return df


def download_uci():
    os.makedirs(DATA_DIR, exist_ok=True)
    target = os.path.join(DATA_DIR, UCI_FILE)

    if os.path.exists(target):
        df = pd.read_csv(target, sep='\t', names=['label', 'text'],
                         encoding='utf-8', on_bad_lines='skip')
        print(f"UCI数据集已存在: {len(df)}条")
        return df

    print("下载UCI SMS Spam Collection...")
    r = requests.get(UCI_URL, stream=True, timeout=60)
    r.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for name in z.namelist():
            if name.endswith('SMSSpamCollection'):
                with z.open(name) as f:
                    content = f.read().decode('utf-8', errors='replace')
                with open(target, 'w', encoding='utf-8') as out:
                    out.write(content)
                break

    df = pd.read_csv(target, sep='\t', names=['label', 'text'],
                     encoding='utf-8', on_bad_lines='skip')
    print(f"下载完成: {len(df)}条")
    return df


def build_bilingual_dataset():
    if os.path.exists(BILINGUAL_CSV):
        os.remove(BILINGUAL_CSV)
        print("删除旧数据集，重新生成")

    en_df = download_uci()
    en_df['label'] = en_df['label'].map({'ham': 0, 'spam': 1})

    cn_df = generate_chinese_sms()

    merged = pd.concat([en_df, cn_df], ignore_index=True)
    merged = merged.sample(frac=1, random_state=42).reset_index(drop=True)
    merged.to_csv(BILINGUAL_CSV, index=False, encoding='utf-8-sig')
    print(f"合并数据集: {len(merged)}条 (EN:{len(en_df)}, CN:{len(cn_df)})")
    return merged


if __name__ == '__main__':
    df = build_bilingual_dataset()
    print(f"标签分布:\n{df['label'].value_counts()}")
    print(f"样本预览:\n{df.head().to_string()}")
