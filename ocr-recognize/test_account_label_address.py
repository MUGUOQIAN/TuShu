import unittest

from ocr_engine import _is_account_label_line, _map_business_card_fields


class AccountLabelAddressTest(unittest.TestCase):
    def test_account_label_does_not_replace_street(self):
        labels = [
            "苏宁号：sn123",
            "苏宁易购号：snyg1",
            "唯品会号：vip88",
            "当当号：dd001",
            "快团团号：ktt9",
            "微信小店号：wxshop1",
            "抖音小店号：dyshop2",
            "云闪付号：ysf4",
            "Skype号：skype.user",
            "WhatsApp号：wa123",
            "Telegram号：tguser",
            "Line号：lineid",
            "陌陌号：momo9",
            "店铺号：shop01",
            "门店号：store02",
            "网点号：branch03",
            "运单号：SF123456",
            "大众点评号：dp1",
            "携程号：ctrip1",
            "国美号：gm1",
        ]
        for label in labels:
            with self.subTest(label=label):
                result = _map_business_card_fields(
                    [
                        "李娜",
                        label,
                        "上海市浦东新区世纪大道100号",
                    ]
                )
                self.assertEqual(result["姓名"], "李娜")
                self.assertEqual(result["地址"], "上海市浦东新区世纪大道100号")
                self.assertNotEqual(result["地址"], label)

    def test_account_number_label_does_not_replace_street(self):
        labels = [
            "苏宁号码：sn999",
            "店铺号码：shop99",
            "门店号码：st88",
            "微信小店号码：wx2",
            "skype号：skype.user",
            "line号：lineid",
        ]
        for label in labels:
            with self.subTest(label=label):
                result = _map_business_card_fields(
                    [
                        "郑洁",
                        label,
                        "武汉市武昌区中南路1号",
                    ]
                )
                self.assertEqual(result["姓名"], "郑洁")
                self.assertEqual(result["地址"], "武汉市武昌区中南路1号")

    def test_company_name_containing_account_label_does_not_replace_street(self):
        samples = [
            "江苏省苏宁号科技有限公司",
            "唯品会号科技有限公司",
            "微信小店号科技有限公司",
            "江苏省店铺号科技有限公司",
            "云闪付号科技有限公司",
            "大众点评号科技有限公司",
        ]
        for company in samples:
            with self.subTest(company=company):
                result = _map_business_card_fields(
                    [company, "南京市玄武区中山东路1号"]
                )
                self.assertEqual(result["公司"], company)
                self.assertEqual(result["地址"], "南京市玄武区中山东路1号")

    def test_company_named_after_building_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "苏宁号大厦有限公司",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["公司"], "苏宁号大厦有限公司")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

        result = _map_business_card_fields(
            [
                "网点号大厦有限公司",
                "大连市中山区人民路12号",
            ]
        )
        self.assertEqual(result["公司"], "网点号大厦有限公司")
        self.assertEqual(result["地址"], "大连市中山区人民路12号")

    def test_account_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "苏宁号：shop 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "苏宁号：shop 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

    def test_street_named_like_account_label_is_kept(self):
        samples = [
            "苏宁号路88号",
            "唯品会号巷3号",
            "店铺号18楼",
            "门店号弄3号",
            "Line号路88号",
            "Skype号巷3号",
            "WhatsApp号18楼",
            "Telegram号弄3号",
            "云闪付号路88号",
            "中山路店铺号88号",
            "中山路苏宁号88号",
        ]
        for street in samples:
            with self.subTest(street=street):
                result = _map_business_card_fields(["陈晨", street])
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], "陈晨")

    def test_plain_address_before_account_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "孙悦",
                "地址：北京市朝阳区建国路88号",
                "苏宁号：sn1",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_account_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "店铺号：shop01",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["地址"], "")

    def test_ordinary_card_without_account_label_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "张三",
                "上海玖协机械有限公司",
                "销售经理",
                "13800138000",
                "021-12345678",
                "上海市静安区南京西路100号",
            ]
        )
        self.assertEqual(result["姓名"], "张三")
        self.assertEqual(result["公司"], "上海玖协机械有限公司")
        self.assertEqual(result["职位"], "销售经理")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["座机"], "021-12345678")
        self.assertEqual(result["地址"], "上海市静安区南京西路100号")

    def test_plain_shop_name_without_hao_does_not_skip_street(self):
        result = _map_business_card_fields(
            [
                "张三",
                "苏宁",
                "南京市鼓楼区中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "南京市鼓楼区中山路88号")

        result = _map_business_card_fields(
            [
                "李四",
                "Line: lineid",
                "苏州市工业园区星湖街8号",
            ]
        )
        self.assertEqual(result["地址"], "苏州市工业园区星湖街8号")

    def test_english_label_does_not_match_inside_other_words(self):
        self.assertFalse(_is_account_label_line("Online号：x"))
        self.assertFalse(_is_account_label_line("Pipeline号：p1"))
        self.assertTrue(_is_account_label_line("Line号：lineid"))
        self.assertTrue(_is_account_label_line("Skype号：skype.user"))
        self.assertTrue(_is_account_label_line("WhatsApp号：wa123"))
        self.assertTrue(_is_account_label_line("Telegram号：tguser"))

    def test_nanjing_east_road_is_kept(self):
        result = _map_business_card_fields(
            [
                "何四",
                "南京东路88号",
            ]
        )
        self.assertEqual(result["地址"], "南京东路88号")


if __name__ == "__main__":
    unittest.main()
