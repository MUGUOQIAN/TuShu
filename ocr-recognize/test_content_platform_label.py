import unittest

from ocr_engine import _map_business_card_fields


class ContentPlatformLabelTest(unittest.TestCase):
    def test_baijiahao_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "李娜",
                "内容总监",
                "久协文化有限公司",
                "百家号：lina_baijia",
                "手机：13800138000",
                "上海市徐汇区漕溪北路88号",
                "lina@jiuxie.com",
            ]
        )
        self.assertEqual(result["姓名"], "李娜")
        self.assertEqual(result["公司"], "久协文化有限公司")
        self.assertEqual(result["职位"], "内容总监")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["邮箱"], "lina@jiuxie.com")
        self.assertEqual(result["地址"], "上海市徐汇区漕溪北路88号")

    def test_content_platform_labels_do_not_replace_street(self):
        samples = [
            (["李娜", "百家号：lina_baijia", "上海市徐汇区漕溪北路88号"], "上海市徐汇区漕溪北路88号"),
            (["王强", "企鹅号：qie123", "杭州市西湖区学院路1号"], "杭州市西湖区学院路1号"),
            (["赵敏", "搜狐号：sohu88", "北京市海淀区中关村大街1号"], "北京市海淀区中关村大街1号"),
            (["陈晨", "网易号：netease", "南京市玄武区中山东路1号"], "南京市玄武区中山东路1号"),
            (["孙悦", "西瓜号：xigua", "广州市天河区体育西路1号"], "广州市天河区体育西路1号"),
            (["周宁", "爱奇艺号：iqiyi", "深圳市南山区科技园路1号"], "深圳市南山区科技园路1号"),
            (["吴迪", "优酷号：youku", "成都市武侯区人民南路1号"], "成都市武侯区人民南路1号"),
            (["郑洁", "百家号码：baijia99", "武汉市武昌区中南路1号"], "武汉市武昌区中南路1号"),
        ]
        for chunks, street in samples:
            with self.subTest(chunks=chunks):
                result = _map_business_card_fields(chunks)
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], chunks[0])
                self.assertNotEqual(result["地址"], chunks[1])

    def test_company_name_containing_platform_label_does_not_replace_street(self):
        samples = [
            "江苏省百家号科技有限公司",
            "江苏省企鹅号科技有限公司",
            "江苏省搜狐号科技有限公司",
            "江苏省网易号科技有限公司",
            "江苏省西瓜号科技有限公司",
            "江苏省爱奇艺号科技有限公司",
            "江苏省优酷号科技有限公司",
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
            "百家号大厦有限公司",
            "企鹅号大厦有限公司",
            "爱奇艺号大厦有限公司",
            "优酷号大厦有限公司",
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
                "赵敏",
                "百家号：lina 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "百家号：lina 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

    def test_street_named_like_platform_label_is_kept(self):
        samples = [
            "百家号路88号",
            "企鹅号路88号",
            "搜狐号路88号",
            "网易号路88号",
            "西瓜号路88号",
            "爱奇艺号路88号",
            "优酷号路88号",
            "网易号巷3号",
            "优酷号18楼",
        ]
        for street in samples:
            with self.subTest(street=street):
                result = _map_business_card_fields(["陈晨", street])
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], "陈晨")

    def test_plain_address_before_platform_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "孙悦",
                "地址：北京市朝阳区建国路88号",
                "企鹅号：qie99",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")

    def test_platform_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "爱奇艺号：zhangwei",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["地址"], "")


if __name__ == "__main__":
    unittest.main()
