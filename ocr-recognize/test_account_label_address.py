import unittest

from ocr_engine import _is_account_label_line, _map_business_card_fields


class AccountLabelAddressTest(unittest.TestCase):
    def test_account_label_does_not_replace_street(self):
        labels = [
            "提单号：COSU1234567890",
            "流水号：20261224001",
            "批次号：B20261224",
            "柜号：TCLU1234567",
            "箱号：MSKU1234567",
            "规格型号：ABC-01",
            "型号：ABC-01",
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
            "提单号码：COSU99",
            "流水号码：202699",
            "批次号码：B99",
            "柜号码：TCLU99",
            "箱号码：MSKU99",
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
            "江苏省提单号科技有限公司",
            "流水号科技有限公司",
            "江苏省批次号科技有限公司",
            "柜号科技有限公司",
            "江苏省箱号科技有限公司",
            "型号科技有限公司",
            "江苏省型号科技有限公司",
        ]
        for company in samples:
            with self.subTest(company=company):
                result = _map_business_card_fields(
                    [company, "南京市玄武区中山东路1号"]
                )
                self.assertEqual(result["公司"], company)
                self.assertEqual(result["地址"], "南京市玄武区中山东路1号")

    def test_company_named_after_building_does_not_replace_street(self):
        samples = [
            ("提单号大厦有限公司", "北京市朝阳区建国路88号"),
            ("流水号大厦有限公司", "大连市中山区人民路12号"),
            ("批次号大厦有限公司", "广州市天河区体育西路1号"),
            ("柜号大厦有限公司", "深圳市南山区科技园路8号"),
            ("箱号大厦有限公司", "杭州市西湖区文三路9号"),
            ("型号大厦有限公司", "成都市武侯区人民南路4号"),
        ]
        for company, street in samples:
            with self.subTest(company=company):
                result = _map_business_card_fields([company, street])
                self.assertEqual(result["公司"], company)
                self.assertEqual(result["地址"], street)

    def test_account_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "提单号：COSU1 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "提单号：COSU1 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

        result = _map_business_card_fields(
            [
                "赵敏",
                "型号：ABC-01 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "型号：ABC-01 南京市中山路88号")

    def test_street_named_like_account_label_is_kept(self):
        samples = [
            "提单号路88号",
            "流水号巷3号",
            "批次号18楼",
            "柜号弄3号",
            "箱号路88号",
            "型号路88号",
            "规格型号路88号",
            "中山路提单号88号",
            "中山路流水号88号",
            "中山路箱号88号",
            "中山路柜号88号",
            "中山路型号88号",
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
                "提单号：COSU123456",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_account_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "提单号：COSU123456",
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
                "提单：COSU123",
                "南京市鼓楼区中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "南京市鼓楼区中山路88号")

        result = _map_business_card_fields(
            [
                "李四",
                "流水：20261224",
                "苏州市工业园区星湖街8号",
            ]
        )
        self.assertEqual(result["地址"], "苏州市工业园区星湖街8号")

        result = _map_business_card_fields(
            [
                "王五",
                "批次：B1",
                "杭州市西湖区文三路9号",
            ]
        )
        self.assertEqual(result["地址"], "杭州市西湖区文三路9号")

    def test_mailbox_label_is_not_treated_as_container_number(self):
        result = _map_business_card_fields(
            [
                "周琪",
                "邮政信箱号：1234",
            ]
        )
        self.assertEqual(result["地址"], "邮政信箱号：1234")
        self.assertFalse(_is_account_label_line("邮政信箱号：1234"))
        self.assertFalse(_is_account_label_line("信箱号：1234"))

    def test_label_match_requires_full_account_tag(self):
        self.assertFalse(_is_account_label_line("提单：COSU123"))
        self.assertFalse(_is_account_label_line("流水：20261224"))
        self.assertFalse(_is_account_label_line("批次：B1"))
        self.assertFalse(_is_account_label_line("南京东路88号"))
        self.assertTrue(_is_account_label_line("提单号：COSU123456"))
        self.assertTrue(_is_account_label_line("流水号：20261224001"))
        self.assertTrue(_is_account_label_line("批次号：B20261224"))
        self.assertTrue(_is_account_label_line("柜号：TCLU1234567"))
        self.assertTrue(_is_account_label_line("箱号：MSKU1234567"))
        self.assertTrue(_is_account_label_line("规格型号：ABC-01"))
        self.assertTrue(_is_account_label_line("型号：ABC-01"))
        self.assertTrue(_is_account_label_line("提单号码：COSU99"))
        self.assertTrue(_is_account_label_line("集装箱号：MSKU1234567"))
        self.assertTrue(_is_account_label_line("货柜号：TCLU1234567"))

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
