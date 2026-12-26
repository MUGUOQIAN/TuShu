import unittest

from ocr_engine import _is_account_label_line, _map_business_card_fields


class AccountLabelAddressTest(unittest.TestCase):
    def test_account_label_does_not_replace_street(self):
        labels = [
            "追踪号：SF1234567890",
            "跟踪号：YT987654",
            "提货号：TH001",
            "仓单号：CD2024",
            "舱单号：CD001",
            "出库单号：CK001",
            "入库单号：RK001",
            "采购单号：PO001",
            "航班号：MU5101",
            "航次号：V.123",
            "托盘号：TP01",
            "库位号：A-01",
            "货位号：B-02",
            "炉号：L12",
            "卷号：C88",
            "凭证号：PZ001",
            "单据号：DJ001",
            "申请号：SQ001",
            "审批号：SP001",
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
            "追踪号码：SF99",
            "跟踪号码：YT99",
            "提货号码：TH99",
            "仓单号码：CD99",
            "舱单号码：MN99",
            "出库单号码：CK99",
            "入库单号码：RK99",
            "采购单号码：PO99",
            "航班号码：MU99",
            "航次号码：V99",
            "托盘号码：TP99",
            "库位号码：A99",
            "货位号码：B99",
            "炉号码：L99",
            "卷号码：C99",
            "凭证号码：PZ99",
            "单据号码：DJ99",
            "申请号码：SQ99",
            "审批号码：SP99",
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

    def test_related_tracking_labels_do_not_replace_street(self):
        labels = [
            "物流追踪号：SF123",
            "快递跟踪号：YT123",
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
            "江苏省追踪号科技有限公司",
            "跟踪号科技有限公司",
            "江苏省提货号科技有限公司",
            "仓单号科技有限公司",
            "江苏省舱单号科技有限公司",
            "出库单号科技有限公司",
            "江苏省入库单号科技有限公司",
            "采购单号科技有限公司",
            "江苏省航班号科技有限公司",
            "航次号科技有限公司",
            "江苏省托盘号科技有限公司",
            "库位号科技有限公司",
            "江苏省货位号科技有限公司",
            "炉号科技有限公司",
            "江苏省卷号科技有限公司",
            "凭证号科技有限公司",
            "江苏省单据号科技有限公司",
            "申请号科技有限公司",
            "江苏省审批号科技有限公司",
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
            ("追踪号大厦有限公司", "北京市朝阳区建国路88号"),
            ("跟踪号大厦有限公司", "大连市中山区人民路12号"),
            ("提货号大厦有限公司", "广州市天河区体育西路1号"),
            ("仓单号大厦有限公司", "深圳市南山区科技园路8号"),
            ("舱单号大厦有限公司", "杭州市西湖区文三路9号"),
            ("出库单号大厦有限公司", "成都市武侯区人民南路4号"),
            ("入库单号大厦有限公司", "南京市鼓楼区中山路88号"),
            ("采购单号大厦有限公司", "苏州市工业园区星湖街8号"),
            ("航班号大厦有限公司", "武汉市武昌区中南路1号"),
            ("航次号大厦有限公司", "上海市静安区南京西路100号"),
            ("托盘号大厦有限公司", "青岛市市南区香港中路6号"),
            ("库位号大厦有限公司", "无锡市新吴区长江路16号"),
            ("货位号大厦有限公司", "宁波市鄞州区宁南路1号"),
            ("炉号大厦有限公司", "天津市滨海新区第五大街1号"),
            ("卷号大厦有限公司", "西安市雁塔区高新路1号"),
            ("凭证号大厦有限公司", "重庆市渝中区民族路1号"),
            ("单据号大厦有限公司", "长沙市岳麓区麓谷大道1号"),
            ("申请号大厦有限公司", "合肥市蜀山区长江西路1号"),
            ("审批号大厦有限公司", "厦门市思明区湖滨南路1号"),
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
                "追踪号：SF123 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "追踪号：SF123 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

        result = _map_business_card_fields(
            [
                "赵敏",
                "审批号：SP1 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "审批号：SP1 南京市中山路88号")

    def test_street_named_like_account_label_is_kept(self):
        samples = [
            "追踪号路88号",
            "跟踪号巷3号",
            "提货号18楼",
            "仓单号弄3号",
            "舱单号路88号",
            "出库单号巷3号",
            "入库单号18楼",
            "采购单号弄3号",
            "航班号路88号",
            "航次号巷3号",
            "托盘号18楼",
            "库位号弄3号",
            "货位号路88号",
            "炉号巷3号",
            "卷号18楼",
            "凭证号弄3号",
            "单据号路88号",
            "申请号巷3号",
            "审批号18楼",
            "中山路追踪号88号",
            "中山路仓单号88号",
            "中山路炉号88号",
            "中山路审批号88号",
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
                "追踪号：SF1234567890",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_account_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "仓单号：CD2024",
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
            ("追踪：SF123", "南京市鼓楼区中山路88号"),
            ("跟踪：YT123", "苏州市工业园区星湖街8号"),
            ("提货：TH123", "杭州市西湖区文三路9号"),
            ("航班：MU5101", "上海市静安区南京西路100号"),
            ("申请：SQ1", "北京市朝阳区建国路88号"),
            ("审批：SP1", "广州市天河区体育西路1号"),
        ]
        for label, street in samples:
            with self.subTest(label=label):
                result = _map_business_card_fields(["张三", label, street])
                self.assertEqual(result["地址"], street)

        result = _map_business_card_fields(
            [
                "李四",
                "申请科技有限公司",
                "南京市玄武区中山东路1号",
            ]
        )
        self.assertEqual(result["公司"], "申请科技有限公司")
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
        self.assertFalse(_is_account_label_line("追踪：SF123"))
        self.assertFalse(_is_account_label_line("跟踪：YT123"))
        self.assertFalse(_is_account_label_line("航班：MU5101"))
        self.assertFalse(_is_account_label_line("申请：SQ1"))
        self.assertFalse(_is_account_label_line("审批：SP1"))
        self.assertFalse(_is_account_label_line("南京东路88号"))
        self.assertFalse(_is_account_label_line("信箱号：1234"))
        self.assertTrue(_is_account_label_line("追踪号：SF1234567890"))
        self.assertTrue(_is_account_label_line("跟踪号：YT987654"))
        self.assertTrue(_is_account_label_line("提货号：TH001"))
        self.assertTrue(_is_account_label_line("仓单号：CD2024"))
        self.assertTrue(_is_account_label_line("舱单号：CD001"))
        self.assertTrue(_is_account_label_line("出库单号：CK001"))
        self.assertTrue(_is_account_label_line("入库单号：RK001"))
        self.assertTrue(_is_account_label_line("采购单号：PO001"))
        self.assertTrue(_is_account_label_line("航班号：MU5101"))
        self.assertTrue(_is_account_label_line("航次号：V.123"))
        self.assertTrue(_is_account_label_line("托盘号：TP01"))
        self.assertTrue(_is_account_label_line("库位号：A-01"))
        self.assertTrue(_is_account_label_line("货位号：B-02"))
        self.assertTrue(_is_account_label_line("炉号：L12"))
        self.assertTrue(_is_account_label_line("卷号：C88"))
        self.assertTrue(_is_account_label_line("凭证号：PZ001"))
        self.assertTrue(_is_account_label_line("单据号：DJ001"))
        self.assertTrue(_is_account_label_line("申请号：SQ001"))
        self.assertTrue(_is_account_label_line("审批号：SP001"))
        self.assertTrue(_is_account_label_line("追踪号码：SF99"))
        self.assertTrue(_is_account_label_line("物流追踪号：SF123"))
        self.assertTrue(_is_account_label_line("快递跟踪号：YT123"))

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
