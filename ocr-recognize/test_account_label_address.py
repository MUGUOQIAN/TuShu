import unittest

from ocr_engine import _is_account_label_line, _map_business_card_fields


class AccountLabelAddressTest(unittest.TestCase):
    def test_account_label_does_not_replace_street(self):
        labels = [
            "批号：20241201",
            "订舱号：BK123456",
            "报关单号：CUS123456",
            "封号：SEAL123",
            "发动机号：ENG123456",
            "保单号：POL123456",
            "工单号：WO123456",
            "项目号：PRJ123456",
            "料号：PN123456",
            "专利号：ZL123456",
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
            "批号码：202499",
            "订舱号码：BK99",
            "报关单号码：CUS99",
            "封号码：SEAL99",
            "发动机号码：ENG99",
            "保单号码：POL99",
            "工单号码：WO99",
            "项目号码：PRJ99",
            "料号码：PN99",
            "专利号码：ZL99",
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

    def test_related_lot_and_part_labels_do_not_replace_street(self):
        labels = [
            "生产批号：LOT123",
            "产品批号：LOT456",
            "材料号：MAT123",
            "信封号：XF123",
        ]
        for label in labels:
            with self.subTest(label=label):
                result = _map_business_card_fields(
                    [
                        "周琪",
                        label,
                        "杭州市西湖区文三路9号",
                    ]
                )
                self.assertEqual(result["地址"], "杭州市西湖区文三路9号")

    def test_company_name_containing_account_label_does_not_replace_street(self):
        samples = [
            "江苏省批号科技有限公司",
            "订舱号科技有限公司",
            "江苏省报关单号科技有限公司",
            "封号科技有限公司",
            "江苏省发动机号科技有限公司",
            "保单号科技有限公司",
            "江苏省工单号科技有限公司",
            "项目号科技有限公司",
            "江苏省料号科技有限公司",
            "专利号科技有限公司",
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
            ("批号大厦有限公司", "北京市朝阳区建国路88号"),
            ("订舱号大厦有限公司", "大连市中山区人民路12号"),
            ("报关单号大厦有限公司", "广州市天河区体育西路1号"),
            ("封号大厦有限公司", "深圳市南山区科技园路8号"),
            ("发动机号大厦有限公司", "杭州市西湖区文三路9号"),
            ("保单号大厦有限公司", "成都市武侯区人民南路4号"),
            ("工单号大厦有限公司", "南京市鼓楼区中山路88号"),
            ("项目号大厦有限公司", "苏州市工业园区星湖街8号"),
            ("料号大厦有限公司", "武汉市武昌区中南路1号"),
            ("专利号大厦有限公司", "上海市静安区南京西路100号"),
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
                "批号：20241201 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "批号：20241201 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

        result = _map_business_card_fields(
            [
                "赵敏",
                "专利号：ZL1 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "专利号：ZL1 南京市中山路88号")

    def test_street_named_like_account_label_is_kept(self):
        samples = [
            "批号路88号",
            "订舱号巷3号",
            "报关单号18楼",
            "封号弄3号",
            "发动机号路88号",
            "保单号路88号",
            "工单号巷3号",
            "项目号18楼",
            "料号弄3号",
            "专利号路88号",
            "中山路批号88号",
            "中山路订舱号88号",
            "中山路料号88号",
            "中山路专利号88号",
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
                "批号：20241201",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_account_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "订舱号：BK123456",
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

    def test_plain_words_without_hao_do_not_skip_street(self):
        samples = [
            ("批：20241201", "南京市鼓楼区中山路88号"),
            ("订舱：BK123", "苏州市工业园区星湖街8号"),
            ("报关单：CUS123", "杭州市西湖区文三路9号"),
            ("项目：PRJ1", "上海市静安区南京西路100号"),
            ("专利：ZL1", "北京市朝阳区建国路88号"),
        ]
        for label, street in samples:
            with self.subTest(label=label):
                result = _map_business_card_fields(["张三", label, street])
                self.assertEqual(result["地址"], street)

        result = _map_business_card_fields(
            [
                "李四",
                "项目科技有限公司",
                "南京市玄武区中山东路1号",
            ]
        )
        self.assertEqual(result["公司"], "项目科技有限公司")
        self.assertEqual(result["地址"], "南京市玄武区中山东路1号")

    def test_mailbox_label_is_not_treated_as_account_number(self):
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
        self.assertFalse(_is_account_label_line("批：20241201"))
        self.assertFalse(_is_account_label_line("订舱：BK123"))
        self.assertFalse(_is_account_label_line("报关单：CUS123"))
        self.assertFalse(_is_account_label_line("项目：PRJ1"))
        self.assertFalse(_is_account_label_line("专利：ZL1"))
        self.assertFalse(_is_account_label_line("南京东路88号"))
        self.assertFalse(_is_account_label_line("信箱号：1234"))
        self.assertTrue(_is_account_label_line("批号：20241201"))
        self.assertTrue(_is_account_label_line("订舱号：BK123456"))
        self.assertTrue(_is_account_label_line("报关单号：CUS123456"))
        self.assertTrue(_is_account_label_line("封号：SEAL123"))
        self.assertTrue(_is_account_label_line("发动机号：ENG123456"))
        self.assertTrue(_is_account_label_line("保单号：POL123456"))
        self.assertTrue(_is_account_label_line("工单号：WO123456"))
        self.assertTrue(_is_account_label_line("项目号：PRJ123456"))
        self.assertTrue(_is_account_label_line("料号：PN123456"))
        self.assertTrue(_is_account_label_line("专利号：ZL123456"))
        self.assertTrue(_is_account_label_line("批号码：202499"))
        self.assertTrue(_is_account_label_line("生产批号：LOT123"))
        self.assertTrue(_is_account_label_line("材料号：MAT123"))
        self.assertTrue(_is_account_label_line("信封号：XF123"))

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
