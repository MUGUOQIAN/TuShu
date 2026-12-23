import unittest

from ocr_engine import _is_account_label_line, _map_business_card_fields


class AccountLabelAddressTest(unittest.TestCase):
    def test_account_label_does_not_replace_street(self):
        labels = [
            "快递单号：SF1234567890",
            "订单号：A10086",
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
            "快递单号码：SF99",
            "订单号码：A99",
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
            "江苏省快递单号科技有限公司",
            "订单号科技有限公司",
            "江苏省订单号科技有限公司",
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
                "快递单号大厦有限公司",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["公司"], "快递单号大厦有限公司")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

        result = _map_business_card_fields(
            [
                "订单号大厦有限公司",
                "大连市中山区人民路12号",
            ]
        )
        self.assertEqual(result["公司"], "订单号大厦有限公司")
        self.assertEqual(result["地址"], "大连市中山区人民路12号")

    def test_account_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "快递单号：SF1 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "快递单号：SF1 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

    def test_street_named_like_account_label_is_kept(self):
        samples = [
            "快递单号路88号",
            "订单号巷3号",
            "快递单号18楼",
            "订单号弄3号",
            "中山路快递单号88号",
            "中山路订单号88号",
            "南京东路88号",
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
                "快递单号：SF123456",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_account_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "快递单号：SF123456",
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
                "快递：SF123",
                "南京市鼓楼区中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "南京市鼓楼区中山路88号")

        result = _map_business_card_fields(
            [
                "李四",
                "订单：A10086",
                "苏州市工业园区星湖街8号",
            ]
        )
        self.assertEqual(result["地址"], "苏州市工业园区星湖街8号")

    def test_label_match_requires_full_account_tag(self):
        self.assertFalse(_is_account_label_line("快递：SF123"))
        self.assertFalse(_is_account_label_line("订单：A10086"))
        self.assertFalse(_is_account_label_line("快递号：YT987654"))
        self.assertFalse(_is_account_label_line("南京东路88号"))
        self.assertTrue(_is_account_label_line("快递单号：SF123456"))
        self.assertTrue(_is_account_label_line("订单号：A10086"))
        self.assertTrue(_is_account_label_line("快递单号码：SF99"))
        self.assertTrue(_is_account_label_line("订单号码：A99"))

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
