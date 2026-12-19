import unittest

from ocr_engine import _map_business_card_fields


class AccountLabelAddressTest(unittest.TestCase):
    def test_account_label_does_not_replace_street(self):
        labels = [
            "微店号：wd123",
            "有赞号：yz88",
            "小宇宙号：xyz1",
            "喜马拉雅号：xmly2",
            "得到号：dedao3",
            "支付宝号：ali123",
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
        labels = ["微店号码：wd9", "有赞号码：yz9", "得到号码：dd9", "支付宝号码：ali9"]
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
            "江苏省微店号科技有限公司",
            "有赞号科技有限公司",
            "小宇宙号科技有限公司",
            "喜马拉雅号科技有限公司",
            "得到号科技有限公司",
            "江苏省支付宝号科技有限公司",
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
                "得到号大厦有限公司",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["公司"], "得到号大厦有限公司")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

    def test_account_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "微店号：shop 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "微店号：shop 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

    def test_street_named_like_account_label_is_kept(self):
        samples = [
            "微店号路88号",
            "有赞号巷3号",
            "小宇宙号18楼",
            "喜马拉雅号弄3号",
            "得到号路88号",
            "支付宝号路88号",
            "中山路得到号88号",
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
                "有赞号：yz1",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_account_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "支付宝号：ali123",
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

    def test_dedao_without_hao_does_not_skip_street(self):
        result = _map_business_card_fields(
            [
                "张三",
                "某某科技有限公司",
                "得到：dedao3",
                "上海市浦东新区张江路88号",
            ]
        )
        self.assertEqual(result["地址"], "上海市浦东新区张江路88号")


if __name__ == "__main__":
    unittest.main()
