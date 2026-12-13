import unittest

from ocr_engine import _map_business_card_fields


class SocialAccountLabelTest(unittest.TestCase):
    def test_wecom_id_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "销售经理",
                "久协机械有限公司",
                "企微号：zhangwei_01",
                "手机：13800138000",
                "上海市徐汇区漕溪北路88号",
                "zhangwei@jiuxie.com",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["职位"], "销售经理")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["邮箱"], "zhangwei@jiuxie.com")
        self.assertEqual(result["地址"], "上海市徐汇区漕溪北路88号")

    def test_social_account_labels_do_not_replace_street(self):
        samples = [
            (["李娜", "企微号：zhangwei_01", "上海市徐汇区漕溪北路88号"], "上海市徐汇区漕溪北路88号"),
            (["王强", "企业微信号：sunyue", "上海市浦东新区世纪大道100号"], "上海市浦东新区世纪大道100号"),
            (["赵敏", "钉钉号：lina2024", "北京市海淀区中关村大街1号"], "北京市海淀区中关村大街1号"),
            (["陈晨", "小红书号：xiaohongshu88", "深圳市南山区科技园路1号"], "深圳市南山区科技园路1号"),
            (["周洋", "旺旺号：jiuxie88", "广州市天河区体育西路1号"], "广州市天河区体育西路1号"),
            (["吴迪", "头条号：toutiao123", "南京市中山路88号"], "南京市中山路88号"),
            (["郑凯", "B站号：bilibili99", "杭州市西湖区学院路1号"], "杭州市西湖区学院路1号"),
            (["孙悦", "b站号：bili", "杭州市西湖区学院路1号"], "杭州市西湖区学院路1号"),
        ]
        for chunks, street in samples:
            with self.subTest(chunks=chunks):
                result = _map_business_card_fields(chunks)
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], chunks[0])
                self.assertNotEqual(result["地址"], chunks[1])

    def test_company_name_containing_social_label_does_not_replace_street(self):
        samples = [
            "江苏省企微号科技有限公司",
            "江苏省企业微信号科技有限公司",
            "江苏省钉钉号科技有限公司",
            "江苏省小红书号科技有限公司",
            "江苏省旺旺号科技有限公司",
            "江苏省头条号科技有限公司",
            "江苏省B站号科技有限公司",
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
            "企微号大厦有限公司",
            "钉钉号大厦有限公司",
            "小红书号大厦有限公司",
            "旺旺号大厦有限公司",
            "头条号大厦有限公司",
            "B站号大厦有限公司",
        ]
        for company in samples:
            with self.subTest(company=company):
                result = _map_business_card_fields(
                    [company, "北京市朝阳区建国路88号"]
                )
                self.assertEqual(result["公司"], company)
                self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

    def test_account_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "王强",
                "钉钉号：lina2024 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "钉钉号：lina2024 南京市中山路88号")
        self.assertEqual(result["姓名"], "王强")

    def test_street_named_like_social_label_is_kept(self):
        result = _map_business_card_fields(
            [
                "陈晨",
                "企微号路88号",
            ]
        )
        self.assertEqual(result["地址"], "企微号路88号")

    def test_plain_address_before_social_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "地址：北京市朝阳区建国路88号",
                "小红书号：xh123",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")

    def test_social_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "企微号：zhangwei_01",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["地址"], "")


if __name__ == "__main__":
    unittest.main()
