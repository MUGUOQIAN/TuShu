import unittest

from ocr_engine import _is_account_label_line, _map_business_card_fields


class AccountLabelAddressTest(unittest.TestCase):
    def test_account_label_does_not_replace_street(self):
        labels = [
            "亚马逊号：amz888",
            "1688号：shop1688",
            "微信支付号：wxpay001",
            "物流号：SF123456",
            "快递号：YT987654",
            "阿里号：ali_shop",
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
            "亚马逊号码：amz999",
            "1688号码：shop99",
            "微信支付号码：wxp2",
            "物流号码：SF99",
            "快递号码：YT88",
            "阿里号码：ali1",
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
            "江苏省亚马逊号科技有限公司",
            "1688号科技有限公司",
            "微信支付号科技有限公司",
            "江苏省物流号科技有限公司",
            "快递号科技有限公司",
            "阿里号科技有限公司",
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
                "亚马逊号大厦有限公司",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["公司"], "亚马逊号大厦有限公司")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

        result = _map_business_card_fields(
            [
                "阿里号大厦有限公司",
                "大连市中山区人民路12号",
            ]
        )
        self.assertEqual(result["公司"], "阿里号大厦有限公司")
        self.assertEqual(result["地址"], "大连市中山区人民路12号")

    def test_account_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "亚马逊号：shop 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "亚马逊号：shop 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

    def test_street_named_like_account_label_is_kept(self):
        samples = [
            "亚马逊号路88号",
            "1688号巷3号",
            "微信支付号18楼",
            "物流号弄3号",
            "快递号路88号",
            "阿里号路88号",
            "中山路亚马逊号88号",
            "中山路阿里号88号",
            "杭州市西湖区文三路1688号",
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
                "亚马逊号：amz1",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_account_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "物流号：SF123456",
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
                "亚马逊",
                "南京市鼓楼区中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "南京市鼓楼区中山路88号")

        result = _map_business_card_fields(
            [
                "李四",
                "阿里：ali_shop",
                "苏州市工业园区星湖街8号",
            ]
        )
        self.assertEqual(result["地址"], "苏州市工业园区星湖街8号")

        result = _map_business_card_fields(
            [
                "王五",
                "微信支付：wxpay001",
                "杭州市西湖区文三路90号",
            ]
        )
        self.assertEqual(result["地址"], "杭州市西湖区文三路90号")

    def test_label_match_requires_full_account_tag(self):
        self.assertFalse(_is_account_label_line("亚马逊：amz888"))
        self.assertFalse(_is_account_label_line("阿里：ali_shop"))
        self.assertFalse(_is_account_label_line("微信支付：wxpay001"))
        self.assertFalse(_is_account_label_line("杭州市西湖区文三路1688号"))
        self.assertTrue(_is_account_label_line("亚马逊号：amz888"))
        self.assertTrue(_is_account_label_line("1688号：shop1688"))
        self.assertTrue(_is_account_label_line("阿里号：ali_shop"))
        self.assertTrue(_is_account_label_line("微信支付号：wxpay001"))

    def test_nanjing_east_road_is_kept(self):
        result = _map_business_card_fields(
            [
                "何四",
                "南京东路88号",
            ]
        )
        self.assertEqual(result["地址"], "南京东路88号")

    def test_house_number_1688_alone_is_kept(self):
        result = _map_business_card_fields(
            [
                "何四",
                "文三路",
                "1688号",
            ]
        )
        self.assertEqual(result["地址"], "文三路")

        result = _map_business_card_fields(["何四", "1688号"])
        self.assertEqual(result["地址"], "1688号")


if __name__ == "__main__":
    unittest.main()
